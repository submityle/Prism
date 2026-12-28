# M3 — 10 000 rigid bodies in one frame budget: final performance report

Milestone M3 of the Prism physics core: 10 000 dynamic bodies, one 16.667 ms frame,
sleeping target P99 < 8 ms, awake target P99 < 16.667 ms.

**Headline.** Sleeping is met with a wide margin (mean 0.37 ms, P99 0.35–0.62 ms,
0/600 frames over budget). Awake P50 went from 40.727 ms to a 16.76 ms median —
at budget — but **awake P99 is not met** (19.4–36.8 ms depending on machine load).
The remainder is not narrow phase: it is per-contact-point arithmetic plus
scheduling, and it is documented with counts rather than excuses in
`pkg/prism_physics_core/src/solver/xpbd/mod.rs` (§ "What a ten-thousand-body
frame actually costs"). This report is the long form of that.

## Measurement conditions

- Apple M2, 8 cores, 16 GB, macOS/aarch64. **Shared machine**: three other agents
  build and benchmark in the same checkout and the same `target/`.
- Debug profile with `CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_INCREMENTAL=0`,
  `--features parallel` (8 rayon workers). Every number below is that profile;
  release-profile figures will differ.
- Bench: `benches/scale_10k.rs` (harness `false`), 1 static plane + 10 000 dynamic
  cuboids (half-extent 0.5) spaced 2.0 apart, so **zero box-box pairs**: exactly
  10 000 box-vs-plane manifolds × 4 points per sub-step, 4 sub-steps, 1 position
  iteration per sub-step, `DT = 1/60`.
  `PRISM_BENCH_SCENE=field|stacks|all`, `PRISM_BENCH_MODE=awake|sleep|all`,
  `PRISM_BENCH_WARMUP`, `PRISM_BENCH_SAMPLES`, `PRISM_BENCH_PARALLEL`,
  `PRISM_BENCH_PARALLEL_PLANES`, `PRISM_BENCH_PARALLEL_BUILD`,
  `PRISM_BENCH_ISLAND_REPORT`, `PRISM_BENCH_HASH`.
- **Wall clock on this box is not decision-grade.** The same binary swung
  p50 18.9 → 30.3 ms and p99 39 → 215 ms within one evening. Every claim below is
  therefore either (a) a paired, interleaved A/B from two binaries built back to
  back, or (b) a load-robust work metric: `sample`-derived worker CPU mass, or
  exact counts from `IslandWorkReport`. Where a wall-clock number is quoted it is
  labelled secondary.

## Baseline vs final

Baseline `8b153d185c`, `PRISM_BENCH_WARMUP=120 PRISM_BENCH_SAMPLES=180`:

| scene | mean | P50 | P95 | P99 | over budget |
|---|---|---|---|---|---|
| awake (10 000 awake) | 42.271 | 40.727 | 58.262 | 83.185 | 180/180 |
| sleeping (0 awake) | 24.925 | 23.972 | 29.216 | 36.709 | 180/180 |

Final, `PRISM_BENCH_WARMUP=300 PRISM_BENCH_SAMPLES=600`, 7 awake + 2 sleeping runs,
medians across runs (full spread in parentheses):

| scene | mean | P50 | P95 | P99 | over budget |
|---|---|---|---|---|---|
| awake | 17.47 (15.77–19.04) | **16.76** (15.42–17.49) | 21.6 (17.15–29.10) | 27.9 (19.43–36.79) | 67–469/600 |
| sleeping | 0.369 (0.364–0.374) | 0.356 | 0.418 | **0.58** (0.548–0.622) | 0/600 |

So: sleeping target **met** (~14× margin on P99); awake P50 **at** budget; awake
P99 **not** met, and not met by a margin that load alone explains.

## Per-commit attribution

Each row is the measured effect of that commit; perf commits are separate from
correctness fixes, and every commit's message carries its own before/after table.

| commit | change | measured effect |
|---|---|---|
| `3d593b814b` | allocation-free narrow phase: `PointScratch`/`PolygonScratch` inline buffers, `generate_contacts_into` appends into a caller buffer instead of returning `Vec`s | awake P50 40.727 → 30.502, mean 42.271 → 30.728 |
| `11a75b5aa6` | skip the whole contact pipeline when every dynamic body is asleep (joints/soft bodies/articulations/external generator all absent) | sleeping mean 20.782 → 0.390, P99 29.1 → 0.719 |
| `735eeeb2a0` | persistent fat-AABB broad phase across sub-steps (`DetectionScratch` + `DynamicBvh::update` early-out, slot payloads preserve pair order) | awake mean 30.7 → 20.833, P50 30.5 → 19.912, P95 26.166, P99 32.141 |
| `701d93a1ec` | measure both allocation baselines warm in `tests/bounded_pd_allocation.rs` | none (keeps a strict `warm == baseline` assertion valid now that the solver retains scratch) |
| `657eb760db` | retain island solve scratch across sub-steps (`IslandSolvePool` + `Recyclable`) | paired P50 20.7–22.1 → 18.2–19.7, mean 21.9–23.8 → 19.2–21.1 |
| `536f02e5a9` | gather island scratch inside the parallel region (`GatherSource` of shared slices, because `BodySolverView` carries `&mut` and is not `Sync`) | same window: paired P50 20.760/20.711/22.122 → 19.230/21.070/20.398 mean-equivalent improvement; 800-sample over-budget 800/800 → 726/726/654 |
| `1c7d2ce2f1` | pin the resting fast path against the full pipeline (`resting_fast_path` knob + 200-step world-hash/event comparison) | none (correctness guard for `11a75b5aa6`) |
| `3e1c9c7e08` | drop members the detection/island paths no longer read | none |
| `c1ed23a041` | geometry: `generate_pairs` builds a flat `Vec` + `sort_unstable`/`dedup` instead of a `BTreeSet`; `PersistentBroadPhase` renamed `PairDeltaCache` with docs saying it is **not** incremental | stacks scene (9k overlapping pairs) P50 68.4/66.6/58.2 → 57.1/59.6/46.6, mean −12–14 %; field scene unaffected by construction |
| `fc1b749384` | `SCRATCH_BATCH_TARGET_WORK` 128 → 512 (the 10k field forms 10k single-body islands, so 128 spawned ~150 tasks per sub-step) | paired P50 median 17.593 → 17.309, best 16.548 → 15.137; mean median 18.623 → 17.498 |
| `3aefbd65c2` | plane narrow phase and `ContactConstraint::build` split across threads, order guaranteed by chunk-ordered buffers (`PLANE_CHUNK`/`BUILD_CHUNK` = 1024, `BuildSource` for `Sync` reads) | paired p50 median 19.54 → 18.88, mean 21.17 → 20.07 (~0.6 ms, inside noise but consistently positive, bit-identical); **main-thread busy 49 % → 24.6 %** |
| `b7ea331f56` | docs: feature and joint-limit conditions of the parallel paths | none |
| `10d07d1c1d` | `IslandWorkReport` + `island_work_report` (exact counts, shared `batch_weight` so report cannot drift from the scheduler) | none (instrument) |
| `7d7473a1fc` | `PRISM_BENCH_HASH` world fingerprint for cross-build comparison | none (instrument) |
| `50ffe52e10` | hoist `inv_mass_world`/world inertia out of the velocity point loop (poses frozen during the velocity pass) | worker CPU mass 4040 → 3795 (−6.1 %), `rigid::inv_mass_world` 1314 → 996 (−24 %), bit-identical on three scenes |
| `fdf9c72c04` | module docs: the frame decomposition and the levers closed | none |
| `07472a6e13` | pin the two hot-path invariants (one inverse mass per body per constraint; batch target 512) | none |

An earlier commit of mine, `44186a2cad`, interacted with a defect outside my
scope: it only covered the serial joint-limit branch, and the parallel island
path runs velocity recovery and the velocity solve inside one call, so the limit
projection could not be inserted between them. That surfaced as
`tests/joint_limits_and_drives.rs::fixed_limit_boxes_project_only_the_excess`
failing with `-0.19998573 != 0.2`. It was fixed in `bebe1e8ccc` by computing
`limits_enabled` once per step and forcing the serial island path when any active
joint has an enabled limit — the two paths are documented bit-identical, so the
fallback trades speed only.

## Commit attribution correction

One 19-line change of mine landed inside another author's commit. The change to
`pkg/prism_physics_core/tests/island_allocation.rs` that splits the allocation
check into `ContactConstraint::build_serial` (exactly one allocation) plus a
`manifolds.len().div_ceil(1024) + 2` bound for the parallel build — and adds
`#[cfg(not(feature = "parallel"))] assert_eq!(allocations, 1, ...)` — is **mine**
and is recorded in `4ddd002d09`, whose message describes only a ragdoll/clippy
fix. It was staged explicitly but another session committed its own staged paths
in the same window and picked up mine with them; history is not being rewritten
because this branch is shared with concurrent sessions. The content in `HEAD` is
correct and the invariant it pins is the one described under "Regression guards"
below.

Related caveat on what the equivalence tests actually prove: the
serial-vs-parallel comparisons in `tests/parallel_narrow_phase.rs` are only
meaningful under `--features parallel`. On a default-feature build (`default =
["std"]` in `pkg/prism_physics_core/Cargo.toml`) there is no thread pool, so both
sides of every comparison run the serial code — the tests still execute and still
assert (they are not skipped), they simply compare the serial path against
itself. Bit-identity of the parallel plane pass and the parallel constraint build
is verified by the `--features parallel` run, not by the default-feature run.

## The `sample` decomposition (why the frame is where it is)

After the parallel passes, field/awake, `sample scale_10k 10 5` (by **process
name** — sampling `$!` attaches to the bash wrapper and profiles `__wait4`),
9 threads × 1228 samples, leaf-classified:

- Main thread **24.6 % busy**, 75 % waiting (481 samples in the island solve,
  137 in the plane parallel region); of the 137 inside `detect_contacts_into`,
  137 are the plane-pass wait and 44 are compute; `generate_pairs` ≈ 29.
- Worker leaf shares (3210 busy samples): `solve_constraint_positions` 26.1 %,
  `rigid::inv_mass_world` 15.6 %, `velocity_solve::solve_constraint` 11.6 %,
  `IslandScratch::gather_into` 6.9 %, `apply_position_impulse` 5.9 %,
  `build_into` 4.3 %, `cuboid_plane` 3.8 %, `velocity_solve::apply_pair` 3.5 %,
  `inv_mass_world_for` 3.4 %, the remaining impulse appliers and anchor queries
  to 100 %.
- ⇒ **per-contact-point arithmetic ≈ 76 %**, copied state 6.9 %, narrow phase on
  workers 7 %.
- `IslandWorkReport` on the same scene: **10 000 islands, all single-body,
  `largest_island: 1`, one contact each, 40 rayon batches (5 per worker, weights
  32–512), 10 000 gathered slots per sub-step.**

So the frame is CPU-bound at roughly 25 ms of thread work (≈4 ms serial + a
parallel region using ~2.5 of 8 cores effectively) and runs at ~17–19 ms awake.
The gap to 16.667 ms is not a missing parallelisation of the narrow phase — that
was done and it moved the serial block from 49 % to 24.6 % without moving the
frame, which is what identified the island-solve critical path.

## Three levers measured and closed

1. **Batch granularity** — 128 / 512 / 1024 work units per task: neutral
   (512 kept). 40 tasks over 8 workers is already ~5 rounds per worker.
2. **In-place solo-island solve** — would remove the 6.9 % gather and the
   scatter, but `pkg/prism_physics_core/src/lib.rs:29` is
   `#![forbid(unsafe_code)]` and disjoint `&mut` slot ranges cannot be expressed
   safely without restructuring the body storage. Ceiling is the gather, i.e.
   < 7 %.
3. **Parallel narrow phase and constraint build** — landed and kept
   (bit-identical, consistently positive), but it moved work off the serial
   segment without moving the frame; that is evidence, not a win in itself.

The lever that did pay was removing work from the arithmetic itself: the
velocity-pass hoist (−6.1 % worker CPU mass), plus the earlier allocation
removal and scratch retention.

## Honest conclusion

**The awake 16.667 ms P99 target is not reachable at 10 000 bodies on this
8-core machine under the current architecture**, and the remaining options are
all semantic rather than scheduling:

- The per-point contact arithmetic cannot be cached across *position* points
  without changing results, because the position solve mutates poses between
  points (the velocity pass is the only place where that hoist is legal, and it
  is done).
- Removing the gather/scatter needs either `unsafe` or a chunked body-storage
  representation that keeps island members contiguous in slot space.
- Pushing further with threads past ~2.5 effective cores means attack the
  fork/join structure (4 sub-steps × 2 barriers per frame) or change the
  substep/solve model.

What is defensible and measured: 10k awake at a **16.76 ms median P50** with
zero `unsafe`, bit-identical serial/parallel paths, and a P99 tail bounded by CPU
scheduling and the other tenants of the machine at measurement time (the same
binary swings p99 39 → 215 ms under load). A faster frame that changes results
was explicitly out of bounds for this milestone.

## Final verification

At the time of writing (`CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_BUILD_JOBS=2`):

| suite | binaries | tests passed | failed |
|---|---|---|---|
| `cargo test -p prism_physics_core --features parallel --tests` | 64 | 3283 | 0 |
| `cargo test -p prism_physics_core --tests` (default features) | 56 | 3216 | 0 |

One transient failure appeared mid-run — `joint::ragdoll::skeleton::tests::a_rejected_joint_is_reported_with_its_reason`
— while another agent's edit under `src/joint/` was in flight; it disappeared
once that edit landed. Nothing in `src/joint/**` is mine.

Note on attribution: the allocation-bound fix this round
(`tests/island_allocation.rs`, asserting the serial build's single allocation and
the parallel build's per-chunk buffers separately) was swept into another
agent's commit `4ddd002d09` because we edited a shared file in the same window.
The content is correct and in HEAD; the commit message does not mention it.

## Regression guards a future contributor should not undo

- `tests/resting_fast_path.rs` — the all-asleep early-out must produce the same
  world hashes and contact events as the full path over 200 steps
  (`resting_fast_path = false` forces the full path).
- `tests/parallel_narrow_phase.rs` — parallel plane pass and parallel build must
  be bit-identical to the serial ones over 200 frames, and the plane pass must
  actually split into more than one task when the `parallel` feature is on.
- `tests/island_allocation.rs` — a warm island pool must allocate at most a
  handful of times per solve.
- `tests/bounded_pd_allocation.rs` — retained solver scratch must not add
  per-step allocations (both sides measured warm).
- `velocity_solve::tests::a_four_point_constraint_computes_one_inverse_mass_per_body`
  — a `#[cfg(test)]` counter fails if the inverse masses move back inside the
  per-point loop (bit-identical, so no hash test can catch it).
- `parallel_solve::tests::batch_target_is_the_measured_value` — the batch target
  is pinned at 512 with a pointer to the measurement.

## Warnings for the next person

- **Wall clock is not a decision metric on this box.** Use `sample` worker CPU
  mass and `IslandWorkReport` counts; report wall clock as a secondary column.
- **`sample <pid>` profiles the bash wrapper.** Sample by *process name*
  (`sample scale_10k 10 5`), otherwise you get `__wait4` and conclude nothing.
- **`PairDeltaCache` is not incremental** — `update` re-runs `generate_pairs`
  over the whole tree and only diffs the cached set. It was renamed for that
  reason; do not treat it as a persistent broad phase.
- **ENOSPC silently truncates binaries.** "Permission denied (os error 13)" from
  a test binary, or a build that "finishes" in 0.26 s after an edit, means the
  disk filled and a stale fingerprint was kept. Check free space and binary size
  before believing a failure.
- The parallel plane pass and constraint build only exist with
  `--features parallel` (default is `["std"]`); without it there is no thread
  pool and `parallel_plane_detection`/`parallel_contact_build` are inert.
- `PLANE_CHUNK`, `BUILD_CHUNK` and `SCRATCH_BATCH_TARGET_WORK` decide task
  counts; changing any of them needs a fresh paired measurement, not a guess.
- Do not "optimise" the position pass's per-point `inv_mass_world`: it is
  required for correctness because poses change under Gauss-Seidel.
