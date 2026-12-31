//! Device-resident rigid-body stepping: one host upload, then whole frames that
//! never round-trip through the CPU.
//!
//! [`GpuResidentRigidWorld`] owns a body set, its `LBVH`, the broad-phase
//! histograms, the contact manifolds, the warm-start caches, the joint table and
//! its accumulated impulses, and the solver scratch *on the device*. [`GpuResidentRigidWorld::step`] records one frame —
//! broad phase, narrow phase, incidence, substepped contact solve, integration,
//! then the hierarchy refit — into a single command buffer whose every
//! data-dependent dispatch size comes from an indirect argument block the device
//! itself wrote. The host learns a frame's sizes only by explicitly reading the
//! metrics ring, which is asynchronous and non-blocking.
//!
//! # Why this exists
//!
//! The rest of this crate exposes one-shot, host-in/host-out primitives: upload
//! a slice, run a kernel, read a `Vec` back. That is the right shape for a
//! library primitive and the wrong shape for a frame loop, where the upload and
//! the readback *are* the cost. This module is the frame loop: buffers are
//! allocated once at a capacity, bind groups are built once, and the per-frame
//! work is nothing but recorded dispatches.
//!
//! # Pipeline
//!
//! ```text
//! build_motion_args        gate: zero workgroups when nothing moved last frame
//! build_joint_args         the same gate for the joint stage (only when joints exist)
//! reset_scratch            zero histograms, wake flags, counters
//! capture_frame_pose       store each body's frame-start pose
//! broadphase_count         per-leaf candidate pair counts
//! scan (leaf)              exclusive scan -> per-leaf slab offsets
//! broadphase_fill          emit pairs, owner-major, traversal order
//! build_args               indirect block from the pair counter
//! narrow_phase             pairs -> manifolds (indirect)
//! warm_transfer            adopt last frame's impulses (indirect)
//! incidence_count          contact points per body
//! scan (body)              exclusive scan -> per-body slab offsets
//! incidence_fill           packed (pair, point, side) per body (indirect)
//! incidence_sort           deterministic ascending order per body
//! articulation_wake        wake a whole joint island (only when joints exist)
//! wake_apply               consume this frame's wake requests
//! joint_clear              zero the joint scratch rows (only when joints exist)
//! joint_row_count          joint rows per body
//! scan (joint rows)        exclusive scan -> per-body row slab offsets
//! joint_row_fill           packed (joint, row, side) per body
//! joint_row_sort           deterministic ascending order per body
//! per substep              integrate, warm start, solve and relax contacts, then joints
//! motion_probe             record whether any body left its frame-start pose
//! update_aabb              refresh each body's box in the hierarchy
//! articulation_tick        quiet timers, joint-aware criterion (only when joints exist)
//! articulation_promote     sleep a whole quiet island (only when joints exist)
//! sleep_update             the same two steps for a world with no joints
//! publish_instances        mapped poses -> the renderer's instance table (only
//!                          when a map is authored; skipped, not gated, otherwise)
//! clear_bounds/build_bounds  incremental hierarchy refit
//! counters -> staging       metrics, asynchronous and non-blocking
//! ```
//!
//! # Invariants
//!
//! * **No host synchronisation on the step path.** `step` submits one encoder
//!   and returns. It never calls `poll(Wait)`, never maps a buffer, and never
//!   reads a device-written value. `host_sync_count()` counts the operations
//!   that *do* synchronise — [`read_bodies`], and the blocking wait behind a
//!   metrics drain that has nothing ready — and the test suite asserts the
//!   counter is unchanged across thousands of steps.
//! * **No per-step host allocation.** Every buffer and bind group is built once
//!   at construction at a fixed capacity. The metrics ring holds its staging
//!   buffers and their map callbacks up front.
//! * **Deterministic.** Pair slots are assigned by owner-leaf order and
//!   traversal order, never by atomic arrival; the solver is a Jacobi projection
//!   whose per-body update is a sum over a slab sorted by `(pair, point, side)`
//!   for contacts and by `(joint, row, side)` for joints. Same input, same order,
//!   same result — bit-for-bit, which the determinism test checks.
//! * **The broad phase is gated, not skipped.** `motion_probe` records, after the
//!   last solve pass, whether any body left the pose `capture_frame_pose` stored.
//!   The next frame's `build_motion_args` turns that into a zero-workgroup
//!   indirect dispatch when the answer is "no body moved", so a settled scene
//!   records no broad-phase, narrow-phase, incidence or solve work at all. The
//!   gate can only ever be too open: any pose change — including a rotation of a
//!   fraction of an ULP — re-opens it, so a contact is never missed. The quiet
//!   timer lane (`pos.w`) is deliberately excluded from the comparison, because a
//!   sleeping body ticks its timer while its pose stays fixed.
//! * **A sleeping island is promoted and woken whole.** Sleeping is decided per
//!   joint-connected island, not per body, and waking crosses joints in the frame
//!   it happens: a joint row never connects an awake dynamic body to an asleep
//!   dynamic body, so the solver never pulls an immovable body against a movable
//!   one and the gated frame never freezes half of a moving articulation. See
//!   [Sleeping](#sleeping) for the criterion and its one known gap.
//! * **Fail closed.** Construction rejects unsupported shape *pairs* instead of
//!   inventing contacts; the two runtime capacity failures are latched on device
//!   and poison the world, so a truncated frame is never silently continued.
//!   Nothing is `unwrap`ped on a device-provided value.
//! * **Resident state is owned by the device.** There is no per-frame upload of
//!   poses. Callers must not mix resident stepping with per-frame host edits of
//!   the same bodies; the supported interactions are `step`, `read_bodies`,
//!   `read_joints`, the metrics drain, `wake_body` and the joint mutations, each
//!   with explicit and documented cost. Of those, only `step` must not synchronise,
//!   and only the readbacks and `add_joint` do.
//!
//! # Measured cost
//!
//! Ten-thousand-body scenes on an Apple M2 adapter, complete frames (each frame
//! followed by a device poll, so the number includes submission and execution):
//! a settled grid costs mean 18.1 ms / P50 17.2 ms with the gate set, down from
//! 27.2 ms / 24.6 ms before it; an all-awake grid costs mean 26.4 ms / P50 26.0 ms
//! and reports the gate clear. The residual settled cost is not physics: it is
//! the fixed cost of the passes that must run every frame (pose capture, box
//! refresh, quiet timers, hierarchy refit) plus one dispatch per pass. The CPU
//! core still beats it on a sleeping scene because it skips sleeping bodies
//! wholesale rather than paying per-frame dispatch overhead for a whole array.
//!
//! With 2,000 joints added to the same 10,001-body scenes the two regimes cost
//! (same machine, same run, joints versus none): settled 29.7 ms / 21.9 ms P50,
//! all-awake 53.2 ms / 41.7 ms P50 — about 35 % and 28 % more, and the settled
//! frame still reports the gate set with `pairs == 0`. The joint stage is gated
//! like the contact stage and has its own motion gate (`build_joint_args`, fed by
//! the same frame movement flag): a settled articulated scene reports
//! `joint_workgroups == [0, 0, 0]`, so not one of its passes launched a workgroup.
//! The extra settled cost is therefore dispatch overhead, not joint work — each of
//! the stage's passes is still recorded as a compute pass with a bind group, and
//! the gate builder is one more dispatch per frame.
//!
//! The articulation stage is the exception to that gating story, and deliberately
//! so: a settled articulated frame still records its three small dispatches (timer,
//! promotion, and — on frames whose gate is open — the island wake), because a
//! sleeping island has to keep noticing a poke and the promotion of an island that
//! has just become quiet is what closes the gate in the first place. They are sized
//! by body and island count, not by pairs or joints, so they cost the same on a
//! settled frame as on a busy one.
//!
//! Passive joint damping (`## Passive damping`) measured on the same sixteen-body
//! humanoid dropped on a halfspace — the frame the whole humanoid first slept, the
//! largest body speed and spin it still had when the run ended, the worst anchor
//! separation, and how far the settled articulation differs from the undamped one
//! (the largest change in body-centre distance across a jointed pair):
//!
//! | coefficient | frames to sleep | speed at end | spin at end | worst anchor | shape vs off |
//! | ----------- | --------------- | ------------ | ----------- | ------------ | ------------ |
//! | `0` (off)   | 2168            | 0            | 0           | 0.7 mm       | —            |
//! | `0.25`      | 376             | 0            | 0           | 0.2 mm       | 7.5 cm       |
//! | `0.5`       | 472             | 0            | 0           | 0.6 mm       | 7.1 cm       |
//! | `1`         | > 4000          | 110 mm/s     | 0.46 rad/s  | 6.4 mm       | 7.8 cm       |
//! | `2`         | > 4000          | 51 mm/s      | 0.32 rad/s  | 4.8 mm       | 7.3 cm       |
//! | `8`         | > 4000          | 81 mm/s      | 0.43 rad/s  | 2.4 mm       | 6.8 cm       |
//!
//! A small coefficient is a large win — 4.6x fewer frames at `0.25` — and a larger
//! one is a loss: at `c >= 1` the humanoid never becomes quiet inside 4000 frames,
//! because damping keeps a slow writhing limit cycle alive at 0.3-0.5 rad/s, above
//! the 0.05 rad/s sleep threshold. The benefit is a window, not a monotone
//! improvement, and this module does not pick a coefficient for the caller: the
//! default stays off. The settled pose moves by up to 7.8 cm per jointed pair, which
//! is the fall landing differently rather than the articulation stretching, because
//! the anchors stay within 6.4 mm in every run — damping cannot soften a point row.
//! `measure_joint_damping_against_sleep_latency` in `tests/resident_rigid_ragdoll.rs`
//! reproduces the table.
//!
//! ## Instance publication
//!
//! The publish pass measured on the same ten-thousand-body grids, under three
//! configurations of one scene: no instance capacity, the capacity with no map
//! authored (the pass is skipped, not launched), and every body mapped to its own
//! row (the most work the pass can ever do). Each frame is followed by a device
//! poll, as above.
//!
//! | scene   | configuration    | mean    | P50   | P95     |
//! | ------- | ---------------- | ------- | ----- | ------- |
//! | resting | no instances     | 61.6 ms | 47.4  | 143.0   |
//! | resting | capacity, no map | 47.5 ms | 40.6  | 77.7    |
//! | resting | capacity, mapped | 63.7 ms | 55.2  | 119.3   |
//! | awake   | no instances     | 64.9 ms | 53.2  | 123.2   |
//! | awake   | capacity, no map | 66.8 ms | 53.7  | 139.8   |
//! | awake   | capacity, mapped | 65.3 ms | 59.6  | 100.6   |
//!
//! Those columns do not measure the pass, and saying so is the honest reading: a
//! repeat run of the identical `resting / no instances` configuration moved its P50
//! from 144.6 ms to 47.4 ms, because this machine was compiling and running other
//! work throughout. Mapped versus unmapped differed by 16 ms one way in one run and
//! 3 ms the other — both inside that spread. The cost of the pass is therefore
//! bounded by its traffic rather than measured with a stopwatch: ten thousand bodies
//! is 1.76 MB of pose reads and 480 KB of row writes per frame in one dispatch of
//! 157 workgroups, which at a conservative 100 GB/s of unified bandwidth is about
//! 20 µs — three orders of magnitude below the frame and below this machine's
//! timing noise. `ten_thousand_bodies_publish_cost` in
//! `tests/resident_rigid_instance_publish.rs` reproduces the table and prints the
//! run-to-run spread as its caveat.
//!
//! The storage side is exact. `instance_capacity` rows cost 48 bytes each, plus one
//! `u32` per body for the map and a 16-byte parameter block: at ten thousand bodies
//! and rows that is 520,020 bytes, against a world that already holds about 139 MB.
//! The read-back staging buffer is created on the first
//! [`GpuResidentRigidWorld::read_instances`] and never on the frame path, so a
//! production scene does not pay host-visible memory for a debug path it never
//! takes. `instance_capacity: 0` — the default — costs exactly zero bytes and zero
//! dispatches, and builds a world bit-identical to one built before this feature
//! existed.
//!
//! # Parity with the CPU reference
//!
//! `tests/resident_rigid_parity.rs` steps the same scene through this world and
//! through the crate's CPU twin [`crate::rigid::cpu_solve_contacts_tgs`] for 600
//! steps and compares every body's rest pose and velocity, not an average. The
//! documented tolerances are 2 mm on position and 5 cm/s on velocity for
//! decoupled contacts, and 1 cm for a five-body sphere column, where a Jacobi
//! gather converges measurably differently from a sequential sweep. Sleeping is
//! disabled in that comparison because it is a device-only optimisation.
//!
//! # Instances
//!
//! A renderer draws an instanced scene by binding a per-instance transform table
//! that the host uploads once per frame. For a resident world that upload is the
//! only remaining host round trip in an otherwise device-side pipeline: the bodies
//! are already on the device, and the transforms were about to be copied off it and
//! straight back. `# Instances` is the zero-copy replacement — the world writes what
//! the renderer binds, in the renderer's own layout, on the device, in the frame it
//! integrates.
//!
//! ## The layout contract
//!
//! The table is `instance_capacity` rows of [`INSTANCE_ROW_BYTES`] = 48 bytes each.
//! A row is [`ResidentInstanceRow`], a byte-for-byte mirror of the renderer's
//! `GpuSceneTransform { rows: [[f32; 4]; 3] }` in
//! `pkg/prism_render_architecture/src/gpu_scene/upload.rs`:
//!
//! ```text
//! row = [ m00 m01 m02 tx ]   // rows[0]
//!       [ m10 m11 m12 ty ]   // rows[1]
//!       [ m20 m21 m22 tz ]   // rows[2]
//! ```
//!
//! Row-major affine 3×4, rotation in the leading 3×3, translation in the fourth
//! column — the same convention as the scene transform it replaces, and the same
//! one [`ResidentInstanceRow::from_pose`] produces on the host. This crate does not
//! depend on the render crate and must not start: the layout is replicated here and
//! pinned by hand-written unit tests in `instance.rs` (identity, translation,
//! quarter turn, composition) plus a device test in
//! `tests/resident_rigid_instance_publish.rs`. **If the render struct ever changes,
//! that test fails and this section is what it points at** — the two 48s are one
//! contract in two crates, not two coincidences.
//!
//! Bodies carry a position and an orientation and no per-body scale, so
//! `world = translation(position) * rotation(orientation)` is the *complete*
//! transform: nothing a body owns is dropped on the way to the renderer. The
//! renderer's struct has no scale slot either, which is why this is a mirror rather
//! than a subset.
//!
//! ## The mapping contract
//!
//! The map from body to scene row is authored, not implied. `instance_capacity > 0`
//! allocates the table ([`GpuResidentRigidWorld::instance_buffer`]), and
//! [`GpuResidentRigidWorld::author_instance_rows`] sets the whole map at once as
//! `(body, scene_row)` pairs; [`GpuResidentRigidWorld::instance_row_of`] reads it
//! back on the host. Rules:
//!
//! * **Unmapped bodies write nothing.** A body that is not in the map does not
//!   appear in the pass at all, and its row keeps whatever the last publish left
//!   there. The table is never cleared by physics — a scene that stops drawing an
//!   instance leaves a stale row, and that is the renderer's stale row to overwrite
//!   or ignore, because clearing it here would be a device write to memory nobody
//!   asked for.
//! * **Authoring replaces, never edits.** The map is exactly the last call's slice,
//!   so rebuilding a scene cannot leave a stale assignment behind. A rejected call
//!   (duplicate body, duplicate row, out-of-range body or row, or no table at all —
//!   all [`ResidentRigidError::InvalidInput`]) leaves the previous map in force.
//! * **One writer per row.** Two bodies on one row is rejected rather than resolved
//!   by iteration order: it would be a device-side race, and a renderer would draw
//!   whichever lane landed last. This is the reason the API takes a whole table and
//!   validates both directions before writing a byte.
//! * **Authoring is host-side and free.** It uploads one `u32` per body and counts
//!   no host sync; it must be called between frames, like any other mutation.
//!
//! ## Revision semantics
//!
//! The pass increments one counter lane per frame, surfaced as
//! [`ResidentMetrics::published_revision`]: monotonic across the world's lifetime,
//! advancing by exactly one per frame *while a map is authored*, and staying at zero
//! when it is not, because then the pass does not launch. The lane is the one lane
//! the frame's `reset_scratch` does not clear, which is what makes it monotonic
//! without any host write.
//!
//! Two properties fall out of that. First, "the table is newer than the one I drew
//! last frame" is answerable from the metrics the world already publishes
//! asynchronously — no readback, no fence, no stall. Second, the revision advances
//! on frames where nothing moved, because a settled scene's rows are still the
//! rows the renderer must bind *this* frame; the pass sits outside the movement
//! gate on purpose. It is skipped entirely — zero dispatches, not a cheap one —
//! when the map is empty.
//!
//! ## What the render side still has to do
//!
//! This crate delivers the table and its handle; it does not deliver the binding.
//! To complete the zero-copy path, a renderer must:
//!
//! * **Bind this buffer where its instance table lives.** Its transform table is
//!   already read as a read-only storage buffer — `@group(2) @binding(1)
//!   var<storage, read> scene_current_transforms: array<GpuSceneTransform>` in
//!   `pkg/prism_render_scene/src/shaders/opaque.wesl`, and the same binding under
//!   other group numbers in `visibility.wesl`, `shadow_depth.wesl`,
//!   `shading_resolve.wesl` and `ssr_prepass.wesl`. Pointing that binding at
//!   [`GpuResidentRigidWorld::instance_buffer`]`().buffer` needs nothing beyond the
//!   `STORAGE | COPY_SRC` it is created with: no vertex-stage storage support, no
//!   copy, no upload. The renderer then stops uploading per-instance transforms for
//!   the mapped rows and binds this buffer instead, and the shader's
//!   `affine3_to_square` (`shadow_depth.wesl`) reads the row exactly as
//!   [`ResidentInstanceRow`] wrote it: chunk `k` is linear row `k` with translation
//!   component `k` in its fourth lane.
//! * **Keep its instance order equal to the rows it authored.** `scene_row` is the
//!   renderer's own index; if the scene graph reorders its instances, it must
//!   re-author. Sort the renderer's instances by row and the two orders cannot
//!   disagree.
//! * **Handle the device generation.** A world belongs to one device and one
//!   context; the buffer handle is valid exactly as long as that world is. A
//!   device-lost event invalidates the table with the world, not separately.
//!
//! ## What cannot be delivered here
//!
//! * **Render-side binding and the draw itself.** Out of scope by design (this
//!   crate does not link a renderer).
//! * **`previous_transforms` for temporal reprojection.** A TAA-style pass needs
//!   last frame's table as well as this frame's, and this buffer is overwritten in
//!   place: after the publish pass there is no device-side copy of the previous
//!   frame. Physics can offer a second table and write both, but *which* history
//!   depth a renderer needs (one frame, or one per in-flight frame with its own
//!   row) is a render-side decision, and paying for a second 48 B × capacity buffer
//!   in every physics world would tax scenes that do not reproject. The
//!   recommended composition is a renderer-owned copy of this buffer at the top of
//!   its frame (`copy_buffer_to_buffer`, on the device, one command) — the table is
//!   then exactly as consistent as the renderer's own history, and physics keeps
//!   publishing one buffer.
//!
//! # Joints
//!
//! The joint table is a **slot table of
//! [`ResidentWorldConfig::joint_capacity`] entries**, not a dense list. Joints are
//! authored at construction through
//! [`GpuResidentRigidWorld::new_with_joints`], and from then on added and removed
//! between frames through [`GpuResidentRigidWorld::add_joint`] and
//! [`GpuResidentRigidWorld::remove_joint`] — spawning or dismembering a ragdoll no
//! longer means rebuilding the world. The capacity defaults to 0, which builds a
//! world with no joint stage at all and keeps an existing caller's bytes and frame
//! cost unchanged.
//!
//! ## Runtime add and remove
//!
//! * **A handle names a joint, not a slot.** `add_joint` mints a
//!   [`ResidentJointHandle`]; `remove_joint` consumes one. A retired slot's
//!   generation increments, so removing a handle twice, or removing a handle whose
//!   slot was since reused, is rejected
//!   ([`ResidentRigidError::JointHandleReleased`]) rather than deleting a stranger.
//!   Each handle carries the id of the world that minted it, so handing one to a
//!   different world is [`ResidentRigidError::JointHandleUnknown`]. A joint authored
//!   at construction has no handle until [`GpuResidentRigidWorld::joint_handle`]
//!   mints one for its slot.
//! * **Slots come from a last-in-first-out free list.** Removing a joint returns
//!   its slot to the list and the next add takes it, so the same add/remove script
//!   produces the same slot assignment on every run.
//! * **A retired slot is tagged, not erased.** `remove_joint` stamps
//!   `JOINT_KIND_DEAD` over the slot's kind tag and zeroes that slot's accumulated
//!   impulses and row impulses. Every joint kernel returns before touching a counter
//!   or a row when it sees the tag, so a hole costs one dispatch lane and cannot
//!   inflate a live joint's relaxation factor through `joint_fanout`. Every *live*
//!   joint keeps its accumulated impulse across a mutation, so its warm start
//!   resumes exactly where it was: a churn on one island is bit-identical to no
//!   churn at all on another, which the runtime test asserts frame by frame.
//! * **The dispatch extent follows the table, not the live count.** Both the joint
//!   parameter block and the joint-args gate carry `joint_extent()`, one past the
//!   highest live slot. The live count would skip a live joint sitting above a hole;
//!   the capacity would dispatch over slots no joint ever occupied. The row table is
//!   sized from the capacity (`2 * JOINT_ROWS * capacity`), so the number of rows
//!   never depends on how many joints are live.
//! * **Connectivity is re-derived on mutation.** The host union-find over the live
//!   slots is the same one construction runs; a mutation re-bakes `body_joints`,
//!   `body_joint_offsets`, `component_bodies` and `component_offsets`, republishes
//!   the island and joint counts, and raises the moved flag. That is a mutation-time
//!   cost of a few microseconds and five small uploads, paid once per mutation, never
//!   per frame.
//! * **Adding a joint wakes the merged island.** The two bodies may have belonged to
//!   islands that disagreed about being at rest. The whole merged island is woken —
//!   flags and quiet timer — before the next frame, because waking only the two
//!   endpoints could leave a joint row connecting an awake dynamic body to an asleep
//!   one, which is exactly the state the sleep stage cannot recover from. Removing a
//!   joint wakes nothing: splitting an island produces subsets of a homogeneous set,
//!   and the re-baked connectivity drops the association, so no body is left asleep
//!   *because of* a joint that no longer exists.
//! * **A mutation may cost a host sync; a frame may not.** `add_joint` performs one
//!   body readback, because a joint's reference pose (its anchors' relative
//!   placement, a revolute's `axis_b`, a cone limit's rest orientation) and its
//!   static-pair check are facts about where the world *is*, which only the device
//!   knows. It counts in `host_sync_count()`. `remove_joint` reads nothing. Both are
//!   documented in the method that spends it.
//! * **The instance map follows the same rules.** It is authored by replacing the
//!   whole table ([`GpuResidentRigidWorld::author_instance_rows`]), never by
//!   editing one entry, and it is subject to the same "between frames, same
//!   thread" rule as a joint mutation: the table it uploads is read by the next
//!   frame's publish pass, and authoring costs no host sync because the map is
//!   entirely a host-side decision. See `# Instances`.
//! * **Forbidden mid-step.** Mutations must be called between frames: while no
//!   `step` is outstanding, before the next one, in the same thread that owns the
//!   world. They rewrite one joint slot, the articulation tables and the joint
//!   stage's dispatch counts, and a frame already submitted would see a table
//!   halfway through that rewrite. There is no re-entrancy guard because there is no
//!   legitimate re-entrant caller: the world is `&mut self` for both.
//!
//! The contract a joint keeps:
//!
//! * **Two kinds.** [`ResidentJoint::Ball`] removes three translational degrees of
//!   freedom at a coincident point. [`ResidentJoint::Revolute`] removes the same
//!   point plus the two rotations about the axes perpendicular to its hinge, so an
//!   arm can only turn about the authored axis.
//! * **One row set per side, and a row table sized for both.** A joint between two
//!   movable bodies contributes its row set to *each* of them, so the row table is
//!   `2 * JOINT_ROWS * joint_capacity` rows. Sized at one side it silently dropped
//!   the second body's rows in any scene that used its whole joint capacity — a
//!   scene with slack is fine and a scene without it is wrong, which is exactly the
//!   shape of a ragdoll (`joint_capacity == joint count`): a three-joint chain held
//!   and a sixteen-body humanoid dislocated by metres. Each body's row set is built
//!   count → scan → fill in ascending `(joint, row)` order, so the solve order is a
//!   function of the authored table and nothing else.
//! * **The accumulated impulse is one substep's total, not one frame's.** Per joint
//!   the device keeps the point impulse and (for a revolute hinge) the two angular
//!   impulses it applied during the *previous substep*. Each substep replays that
//!   value exactly once — `joint_warm_start` spreads it over the joint's rows,
//!   `joint_apply` gathers it into the bodies — and each of the substep's iterations
//!   then adds its `1/fanout`-relaxed delta to the same accumulator, so what the
//!   next substep replays is the corrected total for the substep that just ran.
//!   There is no second buffer and no frame-boundary reset because there is nothing
//!   to reset towards: the value is re-derived from the live velocity every substep
//!   rather than being a frame total that later substeps would add to. Measured on a
//!   1 kg link hanging under gravity, the stored point impulse is 0.177 / 0.044 /
//!   0.011 N·s at 1 / 4 / 16 substeps — one substep's share (`m * g * dt / S`), not
//!   the frame's 0.164 N·s.
//! * **The relax pass re-derives at full correction.** The last pass to touch the
//!   velocity in a substep applies the full delta instead of `1/fanout`, exactly as
//!   the contact relax pass does. That is what keeps the accumulator honest: a joint
//!   row only ever adds relaxed deltas, so an over-applied seed is retracted at no
//!   better than `1 - (1 - 1/fanout)^M` per substep over `M` iterations, where a
//!   contact's `max(x + raw, 0)` clamp can undo its whole accumulator in one
//!   iteration. Under-relaxing the last pass left the tail of every warm start in
//!   the velocity to be replayed again next substep; at full correction it removes
//!   it, which cuts the sixteen-body ragdoll's second-half energy proxy from 48.8 to
//!   9.8 and its final value from 8.3 to 2.5, and improves the ball-chain
//!   device/host parity from 3.2e-6 m to 1.9e-6 m.
//! * **Joints and contacts see each other inside the iteration.** Joint rows are
//!   solved immediately after each contact `gather_apply` in the same substep and
//!   the same iteration count: block Gauss-Seidel between the two row sets, Jacobi
//!   within each. A jointed body leaning on the ground converges as one system
//!   rather than as a joint applied to a body the contacts have already finished
//!   with.
//! * **The velocity solve carries no Baumgarte bias.** A warm-started accumulator
//!   that carries a bias term re-injects that term as momentum every substep, which
//!   is not a small error: a 1:1000 mass-ratio chain free-falls in a scene that
//!   should hang. Position error is removed instead by a pose-level pass
//!   (`joint_project`) that changes no velocity, so it cannot add energy; the relax
//!   iterations then re-solve the anchor velocities against the corrected pose.
//! * **Limits are unilateral and position-level.** A ball joint's `cone_limit` is a
//!   half-angle on the total deviation of the second body from its construction
//!   orientation (swing and twist together — a ball joint has no second authored
//!   axis to separate them, so this is stricter than a swing-only cone). A revolute
//!   joint's `limit` is a symmetric-or-not interval on the hinge angle. Both are
//!   enforced by a position correction plus a velocity that cancels only the
//!   component driving deeper into the stop, so a limit removes energy at impact
//!   instead of bouncing.
//! * **A motor is a bounded drive.** [`ResidentJointMotor`] asks for the impulse
//!   that would reach `target_velocity`, clamps that impulse to
//!   `max_effort * substep` before applying it, and never accumulates: an
//!   under-powered motor saturates and holds a sub-target speed rather than winding
//!   up, and a motor driving into a stop settles instead of oscillating.
//! * **Rejection before device state, never a half-solved frame.** A joint naming a
//!   body that does not exist, connecting two immovable bodies, carrying a
//!   zero-length or non-finite revolute axis, a non-finite anchor, a cone outside
//!   `[0, π]`, a stop pair with `lower > upper`, a span beyond one turn, or a motor
//!   whose target or effort is not finite is rejected by
//!   [`validate_scene_with_joints`] before any device allocation, and by
//!   [`GpuResidentRigidWorld::add_joint`] before it touches the free list, the
//!   generation table or the device table — the same five rejections, so a joint is
//!   refused for the same reason however it was authored. An add adds two more
//!   (unknown handle, released handle) and one shared with construction (capacity
//!   exhausted).
//!   [`GpuResidentRigidWorld::read_joints`] reads the live slots back as
//!   [`ResidentJointSnapshot`] values in slot order, for inspection, and costs one
//!   host sync like any other readback.
//!
//! Deliberately not implemented on a joint: breaking, joint friction, position-
//! target/PD motor modes, distance, fixed, and prismatic joints (all of those exist
//! on the CPU core and would each need their own row layout), and misaligned
//! authored anchors are *not* rejected — a joint whose two anchors start apart
//! snaps together on the first substep, which is a legitimate way to author a pose
//! but shows up as a velocity spike. A live joint is never retargeted either:
//! changing an anchor, an axis or a limit means removing the joint and adding it
//! again, which is cheap now that it is a slot operation.
//!
//! One measured caveat belongs in this contract: with the default 4 substeps at
//! 60 Hz a 1:1000 mass-ratio chain does not hold — the Jacobi accumulation needs
//! roughly 16 substeps for that. The parity tests state the configuration they use
//! and their distributions.
//!
//! ## Passive damping
//!
//! A joint carries a passive damping coefficient in `N*m*s/rad`,
//! [`ResidentJointDamping`], defaulting to [`ResidentJointDamping::ZERO`] so a scene
//! that does not ask for it is bit-identical to the kernel that had no term at all —
//! `tests/resident_rigid_joint_damping.rs` pins a trace captured from that kernel
//! before the term existed. It travels in `GpuJoint::limit.w`, is set per scene by
//! [`ResidentWorldConfig::joint_damping`] and per joint by
//! [`GpuResidentRigidWorld::set_joint_damping`], which costs one four-byte upload and
//! no sync.
//!
//! The term is the CPU core's passive damping applied to the joint's **free
//! rotation**: one coordinate for a revolute's hinge, three for a ball. The physical
//! force is `-c * qd`, integrated with backward Euler inside the substep, exactly as
//! `prism_physics_core::solver::xpbd::joint_damping` does it for scalar coordinates:
//!
//! ```text
//! qd_new = qd - h * c * qd_new   =>   qd_new = qd * W / (W + h * c)
//! lambda = -(qd * W) * h * c / (W + h * c)
//! ```
//!
//! where `h` is the substep and `W = J M^-1 J^T` the effective inverse inertia about
//! the damped axis (`angular_inverse_mass` in the kernel). The decay factor
//! `W / (W + h*c)` lies in `(0, 1]` for every `c >= 0`, so the term is a contraction:
//! it cannot overshoot the equilibrium, inject energy, or diverge at a large
//! coefficient. The torque is written into a joint row the solver already gathers and
//! is zeroed again by the first solve of the substep, so it is applied exactly once
//! per substep and adds no pass, buffer or binding.
//!
//! The CPU core refuses to damp a `Spherical` joint (`JointDampingFailure::
//! UnsupportedFamily`). This one does not: a ball damps its three world-axis
//! components, which is the diagonal of the coupled backward-Euler system — exact for
//! a sphere, mildly over-damped for an asymmetric body. Without that the ragdoll,
//! which is built entirely from ball joints, could not be damped at all.
//!
//! Damping touches only the free rotation. The point rows that hold the anchors
//! together are not softened, so damping cannot pull a joint apart or sag it through
//! its anchors; the measured settled poses below are the chaotic topple landing
//! somewhere else, not the articulation stretching. What damping buys and costs is
//! in `# Measured cost`.
//!
//! # Sleeping
//!
//! An unjointed body decides on its own: `sleep_update` ticks its quiet timer
//! while `|v|` and `|omega|` are both under [`ResidentWorldConfig::sleep_linear_velocity`]
//! and [`ResidentWorldConfig::sleep_angular_velocity`], and puts it to sleep after
//! [`ResidentWorldConfig::sleep_time`]. That criterion cannot be satisfied by an
//! articulation, and the reason is structural rather than a threshold that is set
//! too tight: the quantity a jointed body would have to compare against the
//! threshold is its *own* velocity, while the solver's job is to hold its anchor
//! equal to its neighbour's — so the two bodies keep handing each other a small
//! relative swing (measured on the sixteen-body ragdoll: joint-anchor residuals of
//! 0.03–0.17 m/s in every frame after the fall, forever, with the pose visibly
//! fixed). A world built with joints therefore runs the articulation stage instead
//! (`resident_rigid_articulation.wgsl`), and `sleep_update` is not recorded for it.
//!
//! The contract:
//!
//! * **The criterion for a jointed body is the joint's own residual.** For each
//!   incident joint, the velocity of the body's anchor point — `v + omega x r`,
//!   not just `v` — is compared with the velocity of the neighbouring body's anchor
//!   point; the body is quiet when every incident joint's anchor pair is within
//!   `sleep_linear_velocity` of each other. A body with no incident joint keeps the
//!   absolute test, so an unjointed body's trajectory is bit-identical to before.
//! * **Promotion is island-atomic.** An island sleeps only when every one of its
//!   dynamic bodies has been quiet for `sleep_time` (the minimum of the island's
//!   timers) *and* the island's mean velocity is under `sleep_linear_velocity`, so
//!   an island that is falling, sliding or being carried as a whole cannot sleep on
//!   a zero relative velocity alone. Every one of the island's bodies is promoted
//!   in the same pass, which is what keeps the invariant below true.
//! * **Waking is island-wide, in one frame.** `articulation_wake` runs before
//!   `wake_apply`: if any dynamic body of an island is awake — or has a wake
//!   request from this frame's narrow phase — every sleeping body of that island is
//!   woken in the same frame. Wake propagation therefore has no hop limit: a chain
//!   of three, or a sixteen-body ragdoll, wakes whole in the frame it is poked.
//! * **The invariant both rules enforce: a joint row never connects an awake
//!   dynamic body to an asleep dynamic body.** This is what makes the gated frame
//!   sound. A gated frame reuses the previous frame's pair set and launches no
//!   joint row work, so it is only correct if no live constraint spans the
//!   awake/asleep boundary; promotion and waking are both island-wide, so after
//!   `wake_apply` every island is uniformly awake or uniformly asleep.
//!
//! A sleeping island's frame is gated like any other: `skipped == 1` and
//! `joint_workgroups == [0, 0, 0]`. Measured on the sixteen-body humanoid: the drop
//! test's 600-frame window ends with the island still moving (mean |v| 0.04 m/s,
//! worst body 0.15 m/s), and with the criterion above it first sleeps at **frame
//! 2168** of the same scene (36.1 s of simulated time, residual 0 m/s, all sixteen
//! bodies asleep in one frame, no frame in between with a partially asleep island).
//! That is the honest reading of "the ragdoll never sleeps": the residual the
//! per-body criterion was chasing does decay, but three times slower than the test
//! window, and no per-body threshold would have found it.
//!
//! Deliberately not attempted: an island whose relative velocities are quiet and
//! whose mean linear velocity is zero but which is spinning rigidly about its own
//! centre of mass in free space can sleep — the guard on travel is linear only.
//! Catching that needs support bookkeeping (a "touched something static this frame"
//! bit) which this stage does not keep, and on a gravity scene it cannot happen.
//!
//! # Not supported (by design, not by omission)
//!
//! * Soft bodies, cloth, `MPM` particles, fluids, and fracture: those live in
//!   their own resident modules and do not interoperate with this stepper yet.
//! * Articulations beyond single joints: a joint constrains a pair of bodies.
//!   Chains and trees are authored as a set of pairs (which is all a ragdoll
//!   needs) and solved as a second row set in the same iterations; there is no
//!   loop-closing constraint graph, no joint-limit coupling across a chain, and no
//!   articulated-body reduced-coordinate solve. See [`ResidentJoint`] for what a
//!   single joint does and does not constrain.
//! * Two halfspaces in one scene: plane against plane has no bounded contact
//!   patch, so that is the one shape pair the construction check still rejects
//!   with [`ResidentRigidError::UnsupportedPair`]. Every other pair carries an
//!   exact kernel: sphere/sphere, sphere/box, box/box, sphere/halfspace,
//!   box/halfspace, capsule/sphere, capsule/halfspace, capsule/box, and
//!   capsule/capsule.
//! * A capsule whose segment is not centred on its body origin: the resident
//!   body position *is* the centre of mass, so there is nowhere to store a
//!   centre-of-mass offset and the scene is rejected as an invalid input rather
//!   than simulated as a body whose mass sits away from its shape.
//! * Per-frame host edits of body state, mid-simulation body insertion or
//!   removal, and retuning the configuration without rebuilding.
//! * Continuous collision detection: momentum is resolved at discrete substeps,
//!   so a body moving more than its own size per substep may tunnel.
//!
//! Provenance: substepped temporal Gauss-Seidel contact solving follows Macklin
//! et al., "Small Steps in Physics Simulation" (2020) and the soft-constraint
//! form of Macklin et al., "XPBD" (2016); the hierarchy is the linear `BVH` of
//! Karras (2012) refit bottom-up each frame. No Unreal Engine source or derived
//! code.

mod capsule_twin;
mod error;
mod instance;
mod joint;
mod layout;
mod scene;
mod world;

pub use capsule_twin::{capsule_axis_of, resident_manifold, ResidentManifold};
pub use error::{LatchedFailure, ResidentRigidError};
pub use instance::{
    ResidentInstanceBuffer, ResidentInstanceMapping, ResidentInstanceRow, INSTANCE_LAYOUT_VERSION,
    INSTANCE_ROW_BYTES, INSTANCE_ROW_NONE,
};
pub use joint::{
    ResidentJoint, ResidentJointDamping, ResidentJointHandle, ResidentJointKind,
    ResidentJointMotor, ResidentJointSnapshot,
};
pub use scene::{ResidentBody, ResidentShape, ResidentWorldConfig, DEFAULT_FRICTION};
pub use world::{
    GpuResidentRigidWorld, ResidentBodyHandle, ResidentBodySnapshot,
    ResidentContactManifoldSnapshot, ResidentContactPointSnapshot, ResidentMetrics,
};

/// Body flag: the body moves under forces (it has a positive inverse mass).
pub(crate) const FLAG_DYNAMIC: u32 = 1;
/// Body flag: the body is asleep and is solved as immovable.
pub(crate) const FLAG_ASLEEP: u32 = 2;
/// Body flag: a wake request raised by this frame's narrow phase.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "mirrors the device-side wake flag; only the shaders consume it"
    )
)]
pub(crate) const FLAG_WAKE: u32 = 4;

/// Shape kind: sphere.
pub(crate) const SHAPE_SPHERE: u32 = 0;
/// Shape kind: oriented box.
pub(crate) const SHAPE_BOX: u32 = 1;
/// Shape kind: halfspace.
pub(crate) const SHAPE_HALFSPACE: u32 = 2;
/// Shape kind: capsule (segment `a`-`b` plus radius).
pub(crate) const SHAPE_CAPSULE: u32 = 3;
/// Shape kind of a retired body slot.
///
/// A slot that [`remove_body`](world::GpuResidentRigidWorld::remove_body) has
/// returned to the free list stays in the arrays — the bind groups and the
/// hierarchy's leaf set are fixed at construction, so lanes are reused, never
/// reclaimed — and this kind is what every pass keys on to skip it: no contacts,
/// no joint row, no instance row, an inverted bounding box, and a cleared
/// dynamic flag.
pub(crate) const SHAPE_RETIRED: u32 = 4;

/// Largest pair count the resident indirect argument block can express.
///
/// One argument lane covers `65_535` workgroups of 64 items; a pair capacity
/// above that would silently truncate every pair-shaped dispatch, so it is a
/// construction error instead.
pub(crate) const MAX_PAIR_CAPACITY: u32 = 65_535 * 64;

/// Largest joint count the resident indirect argument block can express.
///
/// The same one-lane bound as [`MAX_PAIR_CAPACITY`]: a joint capacity above
/// `65_535` workgroups of 64 would silently truncate every joint-shaped
/// dispatch, so it is a configuration error instead.
pub(crate) const MAX_JOINT_CAPACITY: u32 = 65_535 * 64;

/// Largest body capacity the resident indirect argument block can express.
///
/// The same one-lane bound as [`MAX_PAIR_CAPACITY`]: the per-body dispatch
/// arguments are built on the device from the body array length, and a capacity
/// above `65_535` workgroups of 64 would silently truncate them, so it is a
/// configuration error instead.
pub(crate) const MAX_BODY_CAPACITY: u32 = 65_535 * 64;

/// Validates a scene and configuration without touching a device.
///
/// This is the exact check [`GpuResidentRigidWorld::new`] performs, exposed
/// separately so a headless caller can reject a scene before paying for device
/// setup, and so the rejections are testable without a `GPU`.
///
/// # Errors
///
/// Returns [`ResidentRigidError::TooFewBodies`] for fewer than two bodies,
/// [`ResidentRigidError::InvalidInput`] for a field outside its domain, and
/// [`ResidentRigidError::UnsupportedPair`] for a shape combination the resident
/// narrow phase has no exact manifold for.
pub fn validate_scene(
    bodies: &[ResidentBody],
    config: ResidentWorldConfig,
) -> Result<(), ResidentRigidError> {
    config.validated()?;
    if bodies.len() < 2 {
        return Err(ResidentRigidError::TooFewBodies {
            bodies: bodies.len(),
        });
    }
    if u32::try_from(bodies.len()).is_err() {
        return Err(ResidentRigidError::TooManyBodies {
            bodies: bodies.len(),
        });
    }
    // Slot capacity reserves room for bodies added after construction, so a
    // capacity below the authored count could not hold the scene it was built
    // from. `ResidentWorldConfig::validated` bounds it from above.
    let reserved = config
        .body_capacity
        .map(|capacity| usize::try_from(capacity).unwrap_or(usize::MAX));
    if reserved.is_some_and(|capacity| capacity < bodies.len()) {
        return Err(ResidentRigidError::InvalidInput {
            what: "body capacity",
            reason: "is smaller than the authored body count",
        });
    }
    for body in bodies {
        body.validated()?;
    }

    // Shape-pair support. Every pair of the four kinds has a kernel except two
    // halfspaces, which have no bounded contact patch. One representative of
    // each distinct shape kind is enough: support is a function of the two kinds
    // only.
    let mut kinds: Vec<(ResidentShape, usize)> = Vec::new();
    for body in bodies {
        match kinds
            .iter_mut()
            .find(|(kind, _)| kind.kind() == body.shape.kind())
        {
            Some((_, count)) => *count += 1,
            None => kinds.push((body.shape, 1)),
        }
    }
    for (index, &(a, count_a)) in kinds.iter().enumerate() {
        // Two bodies of the same kind need a kernel between that kind and
        // itself; one body of a kind never pairs with another, so its diagonal
        // is vacuous and must not reject the scene.
        if count_a >= 2 && !pair_is_supported(a, a) {
            return Err(ResidentRigidError::UnsupportedPair {
                a: a.name(),
                b: a.name(),
            });
        }
        for &(b, _) in &kinds[index + 1..] {
            if !pair_is_supported(a, b) {
                return Err(ResidentRigidError::UnsupportedPair {
                    a: a.name(),
                    b: b.name(),
                });
            }
        }
    }
    Ok(())
}

/// Validates a scene, its joints, and the configuration without a device.
///
/// This is the exact check
/// [`GpuResidentRigidWorld::new_with_joints`] performs, exposed separately so a
/// headless caller can reject a scene before paying for device setup. Nothing is
/// allocated on the error path.
///
/// # Errors
///
/// Everything [`validate_scene`] returns, plus the joint rejections documented
/// on [`ResidentJoint`]: a capacity that cannot hold the authored list, a body
/// index outside the scene, a joint between two immovable bodies, a revolute
/// axis with no direction, and a limit or motor value outside its domain.
pub fn validate_scene_with_joints(
    bodies: &[ResidentBody],
    joints: &[ResidentJoint],
    config: ResidentWorldConfig,
) -> Result<(), ResidentRigidError> {
    validate_scene(bodies, config)?;
    joint::validate_joints(joints, bodies, config.joint_capacity)
}

/// Whether the pair of shapes `a` and `b` has a resident manifold kernel.
///
/// Used by the scene validator and by the tests that pin the rejection
/// behaviour; keeping one predicate means the construction check and the
/// documented support matrix cannot drift apart.
#[must_use]
pub(crate) fn pair_is_supported(a: ResidentShape, b: ResidentShape) -> bool {
    match (a, b) {
        // Two infinite planes have no bounded contact patch, and the broad phase
        // never emits a halfspace/halfspace pair (`owner_pairs` skips halfspace
        // partners). Accepting the scene would silently produce no contact at
        // all, so the pair stays a construction error.
        (ResidentShape::Halfspace { .. }, ResidentShape::Halfspace { .. }) => false,
        (ResidentShape::Halfspace { .. }, _)
        | (_, ResidentShape::Halfspace { .. })
        | (ResidentShape::Sphere { .. }, ResidentShape::Sphere { .. })
        | (ResidentShape::Sphere { .. }, ResidentShape::Box { .. })
        | (ResidentShape::Box { .. }, ResidentShape::Sphere { .. })
        | (ResidentShape::Box { .. }, ResidentShape::Box { .. })
        | (ResidentShape::Sphere { .. }, ResidentShape::Capsule { .. })
        | (ResidentShape::Capsule { .. }, ResidentShape::Sphere { .. })
        | (ResidentShape::Capsule { .. }, ResidentShape::Box { .. })
        | (ResidentShape::Box { .. }, ResidentShape::Capsule { .. })
        | (ResidentShape::Capsule { .. }, ResidentShape::Capsule { .. }) => true,
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    fn sphere(x: f32) -> ResidentBody {
        ResidentBody::solid_sphere(Vec3::new(x, 1.0, 0.0), 0.5, 1000.0)
    }

    #[test]
    fn a_single_body_world_is_rejected() {
        let bodies = [ResidentBody::halfspace(Vec3::Y, 0.0)];
        assert!(matches!(
            validate_scene(&bodies, ResidentWorldConfig::default()),
            Err(ResidentRigidError::TooFewBodies { .. })
        ));
    }

    #[test]
    fn two_spheres_and_a_halfspace_are_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            sphere(0.0),
            sphere(2.0),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn a_box_mixed_with_a_sphere_is_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            ResidentBody::solid_box(
                Vec3::new(0.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.5),
                1000.0,
            ),
            sphere(2.0),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn two_boxes_are_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            ResidentBody::static_box(
                Vec3::new(0.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.5),
            ),
            ResidentBody::solid_box(
                Vec3::new(2.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.5),
                1000.0,
            ),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn two_halfspaces_are_rejected() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            ResidentBody::halfspace(Vec3::NEG_Y, 0.0),
        ];
        match validate_scene(&bodies, ResidentWorldConfig::default()) {
            Err(ResidentRigidError::UnsupportedPair { a, b }) => {
                assert_eq!((a, b), ("halfspace", "halfspace"));
            }
            other => panic!("expected a typed rejection, got {other:?}"),
        }
    }

    #[test]
    fn halfspace_against_halfspace_is_the_only_unsupported_pair() {
        let kinds = [
            ResidentShape::Sphere { radius: 0.5 },
            ResidentShape::Box {
                half_extents: Vec3::splat(0.5),
            },
            ResidentShape::Halfspace {
                normal: Vec3::Y,
                offset: 0.0,
            },
            ResidentShape::Capsule {
                a: Vec3::NEG_Y * 0.5,
                b: Vec3::Y * 0.5,
                radius: 0.25,
            },
        ];
        for a in kinds {
            for b in kinds {
                let unsupported = matches!(
                    (a, b),
                    (
                        ResidentShape::Halfspace { .. },
                        ResidentShape::Halfspace { .. }
                    )
                );
                assert_eq!(
                    pair_is_supported(a, b),
                    !unsupported,
                    "{} against {}",
                    a.name(),
                    b.name()
                );
            }
        }
    }

    #[test]
    fn a_capsule_scene_is_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            sphere(2.0),
            ResidentBody::solid_box(
                Vec3::new(4.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.5),
                1000.0,
            ),
            ResidentBody::solid_capsule(
                Vec3::new(0.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                0.5,
                0.25,
                1000.0,
            ),
            ResidentBody::solid_capsule(
                Vec3::new(0.0, 2.0, 0.0),
                glam::Quat::IDENTITY,
                0.5,
                0.25,
                1000.0,
            ),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn two_capsules_are_accepted() {
        let bodies = [
            ResidentBody::static_capsule(Vec3::ZERO, glam::Quat::IDENTITY, 0.5, 0.25),
            ResidentBody::solid_capsule(
                Vec3::new(0.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                0.5,
                0.25,
                1000.0,
            ),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn a_box_against_a_halfspace_is_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            ResidentBody::solid_box(
                Vec3::new(0.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.5),
                1000.0,
            ),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }
}
