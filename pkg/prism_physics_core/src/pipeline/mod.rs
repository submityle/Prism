//! Collision pipeline: broad phase plus narrow phase over a whole world.
//!
//! [`detect_contacts`] walks every live body in a
//! [`PhysicsWorld`](crate::world::PhysicsWorld), finds candidate overlapping
//! pairs with the geometry crate's [`DynamicBvh`], and turns each candidate
//! into a [`ContactManifold`] via the narrow-phase
//! [`generate_contact_in`](crate::collide::generate_contact_in) dispatch. The
//! resulting manifolds carry stable [`BodyHandle`]s so the solver can address
//! bodies by storage slot.
//!
//! # Planes are special
//!
//! A [`ColliderShape::Plane`](crate::collider::ColliderShape::Plane) is an
//! infinite half-space; its local AABB spans the full float range and would
//! poison the BVH (every query would match, and the fat-box maths would
//! overflow to non-finite values). Planes are therefore kept out of the BVH and
//! paired explicitly against every finite body instead.
//!
//! # Pair filtering
//!
//! A pair is only reported when at least one of its bodies is
//! [`BodyKind::Dynamic`](crate::state::body::BodyKind::Dynamic); two
//! static/kinematic bodies can never need contact resolution.
//!
//! # Provenance
//!
//! The broad-phase/narrow-phase split, AABB sweep, and plane special-casing are
//! standard collision-detection engineering (see Ericson, *Real-Time Collision
//! Detection*). This file contains no Unreal Engine source or derived code.

use crate::collide::{generate_contacts_into, ContactManifold};
use crate::collider::{ColliderShape, ShapeRegistry};
use crate::collision_filter::CollisionExclusions;
use crate::math::transform::Isometry;
use crate::state::body::BodyKind;
use crate::state::handle::BodyHandle;
use crate::world::PhysicsWorld;
use glam::Vec3;
use prism_physics_geometry::{generate_pairs, Aabb, DynamicBvh, ProxyId};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::{Mutex, PoisonError};

/// Finite bodies per plane-pairing chunk in the parallel narrow phase.
///
/// Chunks are concatenated in chunk order, so the manifold sequence is the one
/// the serial loop produces; the split only decides which thread runs which
/// slice of it.
#[cfg(feature = "parallel")]
const PLANE_CHUNK: usize = 1024;

/// Below this many plane/finite pairs, the serial loop wins.
#[cfg(feature = "parallel")]
const PARALLEL_PLANE_MIN: usize = 1024;

/// A live body ready for collision: its handle, shape, and world pose.
///
/// The record is stored at its own storage slot in the detection body table, so
/// the slot index doubles as the broad-phase payload and needs no field.
#[derive(Clone, Copy)]
struct PosedBody<'a> {
    /// Stable handle used to stamp the resulting manifolds.
    handle: BodyHandle,
    /// The body's collision shape.
    shape: &'a ColliderShape,
    /// The body's world-space transform.
    pose: Isometry,
    /// The body's simulation category.
    kind: BodyKind,
}

impl PosedBody<'_> {
    /// Returns `true` if this body is a fully simulated dynamic body.
    fn is_dynamic(&self) -> bool {
        self.kind == BodyKind::Dynamic
    }
}

/// Reusable broad-phase and narrow-phase scratch for repeated detection passes.
///
/// A freshly rebuilt [`DynamicBvh`] pays a full sorted insertion — descent plus
/// rebalancing — for every body on every sub-step. Bodies normally move a small
/// fraction of the tree's fat margin (`0.1` world units) between sub-steps, so
/// refitting through [`DynamicBvh::update`] reduces that to a containment test
/// that usually changes nothing.
///
/// The tree keeps the fat boxes it was built with, which only ever makes it
/// report a superset of the pairs a rebuilt tree would report; the narrow phase
/// rejects the extra candidates, so the manifolds and their order are the same
/// as with a fresh tree.
#[derive(Default)]
pub struct DetectionScratch {
    /// Persistent broad-phase tree; payloads are body slots.
    bvh: DynamicBvh,
    /// Live proxy per body slot, `None` when the slot holds no finite body.
    proxies: Vec<Option<ProxyId>>,
    /// Pass stamp per slot, for sweeping proxies that left the tree.
    stamp: Vec<u32>,
    /// Stamp of the current pass.
    generation: u32,
    /// Slots that owned a proxy after the previous pass.
    tracked: Vec<u32>,
    /// Slots that own a proxy after the current pass.
    seen: Vec<u32>,
    /// Slots of finite bodies for the current pass, ascending.
    finite: Vec<u32>,
    /// Slots of infinite planes for the current pass, ascending.
    planes: Vec<u32>,
    /// Per-task manifold buffers for the parallel plane pass.
    ///
    /// Task index is `plane_index * chunks + chunk_index`, so concatenating the
    /// buffers in index order reproduces the serial plane-major ordering.
    #[cfg(feature = "parallel")]
    plane_chunks: Vec<Vec<ContactManifold>>,
    /// Forces the serial plane pass even when the parallel one would pay off.
    ///
    /// Only the `parallel` feature has two passes to choose between; the flag
    /// exists so a test can pin their equivalence.
    pub serial_planes: bool,
    /// Plane tasks the most recent pass split into, `0` when it ran serially.
    ///
    /// Diagnostics for the equivalence test: without it, a silent fallback to
    /// the serial pass would make that test pass without comparing anything.
    plane_tasks: usize,
    /// Manifolds produced by the most recent pass.
    pub manifolds: Vec<ContactManifold>,
}

impl DetectionScratch {
    /// Creates an empty scratch, equivalent to a fresh tree per pass.
    #[must_use]
    pub fn new() -> DetectionScratch {
        DetectionScratch::default()
    }

    /// Returns the manifolds produced by the most recent pass.
    #[must_use]
    pub fn manifolds(&self) -> &[ContactManifold] {
        &self.manifolds
    }

    /// Plane tasks the most recent pass split into, `0` when it ran serially.
    #[must_use]
    pub fn plane_task_count(&self) -> usize {
        self.plane_tasks
    }
}

/// Solver-owned [`DetectionScratch`] with interior mutability.
///
/// Sub-steps run through `&self`, but the tree, the proxy table, and the
/// manifold buffer must survive between sub-steps. The scratch is rented for
/// the duration of one pass and returned with its capacity intact, so a
/// concurrent or re-entrant pass can never observe a half-refitted tree.
///
/// Retained disposable work only; never part of world state or snapshots.
#[derive(Default)]
pub struct DetectionCache {
    /// The stored scratch, present whenever no pass is in flight.
    slot: Mutex<Option<DetectionScratch>>,
}

impl DetectionCache {
    /// Creates a cache with no stored scratch.
    #[must_use]
    pub fn new() -> DetectionCache {
        DetectionCache::default()
    }

    /// Rents the scratch for one pass; the tree is rebuilt if it was lost.
    pub fn checkout(&self) -> DetectionLoan<'_> {
        let scratch = self
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        DetectionLoan {
            cache: self,
            scratch,
        }
    }
}

impl Clone for DetectionCache {
    /// A clone starts cold: retained scratch is disposable per-solver work and
    /// is never duplicated.
    fn clone(&self) -> DetectionCache {
        DetectionCache::new()
    }
}

impl core::fmt::Debug for DetectionCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DetectionCache").finish_non_exhaustive()
    }
}

/// One rented [`DetectionScratch`]; returned to its cache when dropped.
pub struct DetectionLoan<'a> {
    /// Cache the scratch belongs to.
    cache: &'a DetectionCache,
    /// The rented scratch; `None` only when a pass never ran.
    scratch: Option<DetectionScratch>,
}

impl DetectionLoan<'_> {
    /// Returns the rented scratch, creating it if the pass starts cold.
    pub fn scratch_mut(&mut self) -> &mut DetectionScratch {
        self.scratch.get_or_insert_with(DetectionScratch::new)
    }
}

impl Drop for DetectionLoan<'_> {
    fn drop(&mut self) {
        *self
            .cache
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = self.scratch.take();
    }
}

/// Detects all contact manifolds in `world` for the current body poses.
///
/// The returned manifolds have their body handles stamped and follow the frozen
/// [`ContactManifold`] conventions. Bodies without a collider, freed slots, and
/// pairs of two non-dynamic bodies are skipped.
#[must_use]
pub fn detect_contacts(world: &PhysicsWorld) -> Vec<ContactManifold> {
    let mut scratch = DetectionScratch::new();
    detect_contacts_into(world, &mut scratch);
    core::mem::take(&mut scratch.manifolds)
}

/// Detects all contact manifolds in `world` into `scratch`.
///
/// Reuses the scratch's broad-phase tree and buffers, which makes repeated
/// sub-steps on the same world cheap. The resulting manifolds are in
/// `scratch.manifolds`, and they carry the same handles, ordering, and
/// conventions as [`detect_contacts`].
pub fn detect_contacts_into(world: &PhysicsWorld, scratch: &mut DetectionScratch) {
    let mut bodies = Vec::new();
    collect_bodies(world, &mut bodies);

    // Partition into finite bodies (BVH) and infinite planes (paired directly).
    {
        let DetectionScratch {
            finite,
            planes,
            manifolds,
            ..
        } = &mut *scratch;
        finite.clear();
        planes.clear();
        manifolds.clear();
        for (slot, body) in bodies.iter().enumerate() {
            let Some(body) = *body else {
                continue;
            };
            if matches!(body.shape, ColliderShape::Plane { .. }) {
                planes.push(slot as u32);
            } else {
                finite.push(slot as u32);
            }
        }
        manifolds.reserve(finite.len());
    }

    broad_phase_finite(
        &bodies,
        &world.shapes,
        world.collision_exclusions(),
        scratch,
    );
    pair_finite_with_planes(
        &bodies,
        &world.shapes,
        world.collision_exclusions(),
        scratch,
    );
}

/// Gathers every live, collidable body in the world into [`PosedBody`] records.
///
/// The output is indexed by storage slot so a broad-phase payload stays valid
/// across passes.
fn collect_bodies<'a>(world: &'a PhysicsWorld, out: &mut Vec<Option<PosedBody<'a>>>) {
    out.clear();
    out.resize(world.bodies.slot_count(), None);
    for slot in 0..world.bodies.slot_count() {
        let Some(handle) = world.bodies.handle_at_slot(slot) else {
            continue;
        };
        let Some(collider) = world.bodies.collider(handle) else {
            continue;
        };
        let Some(shape) = world.shapes.get(collider) else {
            continue;
        };
        let position = world.bodies.position(handle).unwrap_or(Vec3::ZERO);
        let orientation = world.bodies.orientation(handle).unwrap_or_default();
        let kind = world.bodies.kind(handle).unwrap_or(BodyKind::Static);
        out[slot] = Some(PosedBody {
            handle,
            shape,
            pose: Isometry::new(position, orientation),
            kind,
        });
    }
}

/// Refits the broad-phase tree over the finite bodies and appends their
/// manifolds.
///
/// Bodies that moved less than the tree's fat margin only cost a containment
/// test; new bodies are inserted, and bodies that died or became planes are
/// removed before the tree is queried.
fn broad_phase_finite(
    bodies: &[Option<PosedBody<'_>>],
    shapes: &ShapeRegistry,
    exclusions: &CollisionExclusions,
    scratch: &mut DetectionScratch,
) {
    let DetectionScratch {
        bvh,
        proxies,
        stamp,
        generation,
        tracked,
        seen,
        finite,
        manifolds,
        ..
    } = scratch;
    let slot_count = bodies.len();
    if proxies.len() < slot_count {
        proxies.resize(slot_count, None);
    }
    if stamp.len() < slot_count {
        stamp.resize(slot_count, 0);
    }
    // Advance the pass stamp, wrapping without aliasing a live proxy.
    *generation = generation.wrapping_add(1);
    if *generation == 0 {
        stamp.fill(0);
        *generation = 1;
    }
    let pass = *generation;
    seen.clear();
    for &slot in finite.iter() {
        let slot_index = slot as usize;
        let Some(body) = bodies[slot_index] else {
            continue;
        };
        let aabb = world_aabb(&body);
        stamp[slot_index] = pass;
        match proxies[slot_index] {
            Some(proxy) => {
                bvh.update(proxy, aabb);
            }
            None => {
                proxies[slot_index] = Some(bvh.insert(aabb, u64::from(slot)));
            }
        }
        seen.push(slot);
    }
    // Sweep proxies whose body died, left the world, or turned into a plane.
    for &slot in tracked.iter() {
        let slot_index = slot as usize;
        if stamp[slot_index] == pass {
            continue;
        }
        if let Some(proxy) = proxies[slot_index].take() {
            bvh.remove(proxy);
        }
    }
    core::mem::swap(tracked, seen);
    seen.clear();
    if finite.len() < 2 {
        return;
    }
    for pair in generate_pairs(bvh) {
        let Some(a) = bodies[pair.a as usize] else {
            continue;
        };
        let Some(b) = bodies[pair.b as usize] else {
            continue;
        };
        if !a.is_dynamic() && !b.is_dynamic() {
            continue;
        }
        push_contact(&a, &b, shapes, exclusions, manifolds);
    }
}

/// Pairs every finite body against every plane and appends their manifolds.
fn pair_finite_with_planes(
    bodies: &[Option<PosedBody<'_>>],
    shapes: &ShapeRegistry,
    exclusions: &CollisionExclusions,
    scratch: &mut DetectionScratch,
) {
    #[cfg(feature = "parallel")]
    {
        if planes_worth_parallelising(scratch) {
            pair_planes_parallel(bodies, shapes, exclusions, scratch);
            return;
        }
    }
    pair_planes_serial(bodies, shapes, exclusions, scratch);
}

/// Serial plane pairing: plane-major, ascending finite slot.
fn pair_planes_serial(
    bodies: &[Option<PosedBody<'_>>],
    shapes: &ShapeRegistry,
    exclusions: &CollisionExclusions,
    scratch: &mut DetectionScratch,
) {
    let DetectionScratch {
        finite,
        planes,
        manifolds,
        plane_tasks,
        ..
    } = scratch;
    *plane_tasks = 0;
    for &p in planes.iter() {
        let Some(plane) = bodies[p as usize] else {
            continue;
        };
        push_plane_pairs(&plane, bodies, finite, shapes, exclusions, manifolds);
    }
}

/// Appends one plane's manifolds against a slice of finite bodies, in order.
fn push_plane_pairs(
    plane: &PosedBody<'_>,
    bodies: &[Option<PosedBody<'_>>],
    finite: &[u32],
    shapes: &ShapeRegistry,
    exclusions: &CollisionExclusions,
    manifolds: &mut Vec<ContactManifold>,
) {
    for &f in finite {
        let Some(other) = bodies[f as usize] else {
            continue;
        };
        if !plane.is_dynamic() && !other.is_dynamic() {
            continue;
        }
        push_contact(plane, &other, shapes, exclusions, manifolds);
    }
}

/// Whether the plane pass has enough work to pay for a thread fan-out.
#[cfg(feature = "parallel")]
fn planes_worth_parallelising(scratch: &DetectionScratch) -> bool {
    !scratch.serial_planes
        && scratch.planes.len() * scratch.finite.len() >= PARALLEL_PLANE_MIN
        && scratch.finite.len() > PLANE_CHUNK
}

/// Parallel plane pairing with the serial pass's exact ordering.
///
/// The finite list is cut into [`PLANE_CHUNK`]-sized slices; task
/// `plane * chunks + chunk` writes its own buffer, and the buffers are
/// concatenated in that order. Plane-major order is therefore preserved
/// exactly, so the resulting manifold sequence is the serial one regardless of
/// thread count or scheduling.
#[cfg(feature = "parallel")]
fn pair_planes_parallel(
    bodies: &[Option<PosedBody<'_>>],
    shapes: &ShapeRegistry,
    exclusions: &CollisionExclusions,
    scratch: &mut DetectionScratch,
) {
    let DetectionScratch {
        finite,
        planes,
        manifolds,
        plane_chunks,
        plane_tasks,
        ..
    } = scratch;
    let chunks = finite.len().div_ceil(PLANE_CHUNK);
    let tasks = planes.len() * chunks;
    *plane_tasks = tasks;
    plane_chunks.truncate(tasks);
    while plane_chunks.len() < tasks {
        plane_chunks.push(Vec::new());
    }
    plane_chunks[..tasks]
        .par_iter_mut()
        .enumerate()
        .for_each(|(task, out)| {
            out.clear();
            let Some(&p) = planes.get(task / chunks) else {
                return;
            };
            let Some(plane) = bodies[p as usize] else {
                return;
            };
            let start = (task % chunks) * PLANE_CHUNK;
            let end = (start + PLANE_CHUNK).min(finite.len());
            push_plane_pairs(&plane, bodies, &finite[start..end], shapes, exclusions, out);
        });
    let produced = plane_chunks[..tasks].iter().map(Vec::len).sum::<usize>();
    manifolds.reserve(produced);
    for out in &plane_chunks[..tasks] {
        manifolds.extend_from_slice(out);
    }
}

/// Runs the narrow phase for one ordered body pair and appends the manifold.
fn push_contact(
    a: &PosedBody<'_>,
    b: &PosedBody<'_>,
    shapes: &ShapeRegistry,
    exclusions: &CollisionExclusions,
    manifolds: &mut Vec<ContactManifold>,
) {
    if a.handle == b.handle {
        return;
    }
    // Append the narrow-phase result straight into the caller's buffer, then
    // drop the excluded and self-pairs and stamp the owning handles in place.
    // This keeps the whole pass allocation-free per pair.
    let start = manifolds.len();
    generate_contacts_into(a.shape, &a.pose, b.shape, &b.pose, shapes, manifolds);
    let mut write = start;
    for read in start..manifolds.len() {
        let manifold = manifolds[read];
        if exclusions.allows_leaf_pair(
            a.handle,
            b.handle,
            manifold.leaf_self_collision[0],
            manifold.leaf_self_collision[1],
        ) {
            manifolds[write] = manifold.with_bodies(a.handle, b.handle);
            write += 1;
        }
    }
    manifolds.truncate(write);
}

/// Computes the world-space AABB of a posed finite body from its local AABB.
fn world_aabb(body: &PosedBody<'_>) -> Aabb {
    let (min, max) = body.shape.local_aabb();
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(min.x, max.y, max.z),
        Vec3::new(max.x, max.y, max.z),
    ];
    let world: [Vec3; 8] = core::array::from_fn(|i| body.pose.transform_point(corners[i]));
    Aabb::from_points(&world)
        .unwrap_or_else(|| Aabb::new(body.pose.translation, body.pose.translation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collider::PhysicsMaterial;
    use crate::state::body::{BodyDesc, MassProperties};
    use glam::Quat;

    fn world_with_ground() -> (PhysicsWorld, crate::collider::ColliderHandle) {
        let mut world = PhysicsWorld::with_gravity(Vec3::new(0.0, -9.81, 0.0));
        let plane = world.shapes.insert(ColliderShape::Plane {
            normal: Vec3::Y,
            offset: 0.0,
        });
        (world, plane)
    }

    #[test]
    fn box_resting_on_plane_produces_a_manifold() {
        let (mut world, plane) = world_with_ground();
        let cuboid = world.shapes.insert(ColliderShape::Cuboid {
            half_extents: Vec3::splat(0.5),
        });
        world.spawn(
            BodyDesc::static_at(Vec3::ZERO)
                .with_collider(plane)
                .with_material(PhysicsMaterial::DEFAULT),
        );
        world.spawn(
            BodyDesc::dynamic_at(Vec3::new(0.0, 0.45, 0.0))
                .with_collider(cuboid)
                .with_mass_properties(MassProperties {
                    inv_mass: 1.0,
                    inv_inertia: Vec3::ONE,
                }),
        );
        let manifolds = detect_contacts(&world);
        assert_eq!(manifolds.len(), 1);
        assert!(!manifolds[0].is_empty());
    }

    #[test]
    fn two_static_bodies_are_not_reported() {
        let (mut world, plane) = world_with_ground();
        let cuboid = world.shapes.insert(ColliderShape::Cuboid {
            half_extents: Vec3::splat(0.5),
        });
        world.spawn(BodyDesc::static_at(Vec3::ZERO).with_collider(plane));
        world.spawn(BodyDesc::static_at(Vec3::new(0.0, 0.45, 0.0)).with_collider(cuboid));
        assert!(detect_contacts(&world).is_empty());
    }

    #[test]
    fn separated_boxes_produce_no_contact() {
        let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
        let cuboid = world.shapes.insert(ColliderShape::Cuboid {
            half_extents: Vec3::splat(0.5),
        });
        world.spawn(
            BodyDesc::dynamic_at(Vec3::ZERO)
                .with_collider(cuboid)
                .with_mass_properties(MassProperties {
                    inv_mass: 1.0,
                    inv_inertia: Vec3::ONE,
                }),
        );
        world.spawn(
            BodyDesc::dynamic_at(Vec3::new(5.0, 0.0, 0.0))
                .with_collider(cuboid)
                .with_mass_properties(MassProperties {
                    inv_mass: 1.0,
                    inv_inertia: Vec3::ONE,
                }),
        );
        assert!(detect_contacts(&world).is_empty());
    }

    #[test]
    fn rotation_is_accounted_for_in_world_aabb() {
        let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
        let rod = world.shapes.insert(ColliderShape::Cuboid {
            half_extents: Vec3::new(2.0, 0.1, 0.1),
        });
        let cube = world.shapes.insert(ColliderShape::Cuboid {
            half_extents: Vec3::splat(0.15),
        });
        // A long rod aligned with X, then rotated 90 degrees about Z so it
        // instead spans Y in [-2, 2]. Without rotating the AABB, the broad
        // phase would think it only reaches y = 0.1 and miss the overlap.
        let rod_body = world.spawn(
            BodyDesc::dynamic_at(Vec3::ZERO)
                .with_collider(rod)
                .with_mass_properties(MassProperties {
                    inv_mass: 1.0,
                    inv_inertia: Vec3::ONE,
                }),
        );
        world.bodies.set_orientation(
            rod_body,
            Quat::from_rotation_z(core::f32::consts::FRAC_PI_2),
        );
        // A small cube well above the rod's un-rotated extent but inside the
        // rotated one.
        world.spawn(
            BodyDesc::dynamic_at(Vec3::new(0.0, 1.5, 0.0))
                .with_collider(cube)
                .with_mass_properties(MassProperties {
                    inv_mass: 1.0,
                    inv_inertia: Vec3::ONE,
                }),
        );
        assert_eq!(detect_contacts(&world).len(), 1);
    }
}
