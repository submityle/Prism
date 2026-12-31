# prism_world_frame

`prism_world_frame` sequences one real engine frame across the world
subsystems. The fixed-step clock, the SDF commit barrier, the world simulation,
the streaming tick, and HLOD residency each already own a correct internal
contract; this crate owns only the *frame* contract — what runs when, what a
dropped frame discards, and what survives when a subsystem fails.

It implements no subsystem algorithm. If a stage needs behaviour, the stage's
own crate provides it and this crate calls it.

```text
Clock → Prepare → (Physics → Simulate) × N → Region → Stream → Residency → Seal
```

## What it guarantees

- **Order.** `WorldFrameStage::ORDER` is fixed and original ordering rules are
  preserved, not re-derived: physics runs before simulation inside every
  sub-step (the scheduler's own contract), a physics frame is committed before
  any of its tickets are stepped (the barrier's state machine), the streaming
  tick commits at most once per frame and that commit is the last streaming
  action (its phase ④ is a single atomic reload), and HLOD residency plans only
  after that commit.
- **Budget.** Six dimensions — sub-steps, simulation work, physics work, terrain
  write-back work, streaming work, residency work — are reserved *before* the
  action that spends them. One unit short is a refusal, not a clamp. A stage that
  reports more work than it declared is rejected as an overspend.
- **Failure.** A frame never swallows an error. `WorldFrameError` carries
  `WorldFrameFailure { stage, cause, rollback, recovery }` plus the partial
  report of the frame that failed, so a host can tell what was kept
  (`NothingPublished` / `SubStepsRetracted` / `PublishedRetained`), where it
  stopped, and what the next frame must do (`LaterTimestamp` / `NextFrame` /
  `NextFrameAfterPhysicsAbandon` / `HostRepair`).
- **Determinism.** Time enters only through `advance(now_nanos)`. No hash-order
  iteration, no clock reads, no randomness. Two runs over the same timestamp
  sequence produce reports that compare equal field for field, including the
  frames that failed.

## Usage

```rust
use prism_world::fixed_step::{FixedStepBudget, FixedStepClock};
use prism_world_frame::{WorldFrameBudget, WorldFrameDriver};

let clock = FixedStepClock::new(16_666_667, FixedStepBudget::DEFAULT)?;
let mut driver = WorldFrameDriver::new(
    clock,
    WorldFrameBudget::UNLIMITED,
    (),   // simulation stage
    (),   // physics stage
    (),   // streaming stage
    (),   // residency stage
);

// The first timestamp establishes the origin; nothing is due yet.
let origin = driver.advance(16_666_667, &(), &())?;
assert_eq!(origin.steps_planned, 0);

let report = driver.advance(33_333_334, &(), &())?;
assert_eq!(report.steps_planned, 1);
assert_eq!(report.stage_order, prism_world_frame::WorldFrameStage::ORDER);
```

A real host installs the adapters instead of `()`:

| Stage | Adapter | Feature | Subsystem it binds |
|-------|---------|---------|--------------------|
| simulation | `adapters::simulation::WorldSimStage` | `simulation` (default) | `prism_world_sim::WorldSim` |
| physics | `adapters::physics::SdfPhysicsStage` | `physics` | `prism_world_physics_bridge::SdfPhysicsCommitBarrier` |
| residency | `adapters::residency::HlodResidencyStage` | `residency` | `prism_world_residency::HlodStreamingSelector` |
| terrain write-back | `region_stage::WorldFrameTerrainWriteback<S>` | `region` | `prism_world_terrain::rebuild_regions` (erosion mapping via the host's `WorldFrameErosionSource`) |
| streaming | host-provided | — | `prism_world::streaming_tick::StreamingTickDriver` |

The streaming adapter is the host's job on purpose: `StreamingTickDriver` borrows
`&World` and `&mut SceneTreeLedger` for the duration of a tick, so the binding
must live where those values are owned. The host calls `tick()` and translates
the resulting `StreamingTickReport` into a `StreamingPassReceipt`; this crate
enforces the "at most one commit, and only on the final pass" rule over it.

The terrain stage is opt-in at three levels: the `region` feature, the
`WorldFrameTerrainWriteback` value, and the `WorldFrameErosionSource` the host
implements over its carve bridge. With it installed the frame's terrain
write-back lands between `Simulate` and `Stream`, so a streaming commit can only
publish post-edit geometry.

Only `prism_world` is a hard dependency. The heavy subsystem crates are
optional, so a host that installs one stage links only that one — and with no
features at all the driver still runs a fixed-step frame over the empty stages.

## Seams a host must respect

- The sub-step ticket ledger is **not** the scheduler's step numbering. The
  scheduler rewinds unexecuted steps when a frame aborts; the barrier never
  reclaims a ticket id. The report exposes both (`first_step` versus
  `first_ticket` / `last_ticket`) and never tries to align them.
- A frame with `streaming_stride > 0` may open interim passes, but an interim
  pass may not publish. A stage that can only publish must be installed with
  stride `0`; `try_with_streaming_stride` rejects the combination at assembly
  time instead of failing a frame at runtime.
- Physics work is a flat per-sub-step charge in the adapter (the barrier counts
  sub-steps, not cost). A host with a real cost model injects it with
  `SdfPhysicsStage::with_work_per_step`.
- A residency plan rejected by its own selector leaves the residency state
  untouched, so the failure can be retried on the next frame without repair.

## Documentation

- `docs/world_frame_driver_zh.md` — frame order with a source citation for every
  ordering constraint, budget policy, failure policy, determinism, boundaries.
- `docs/region_stage_design_zh.md` — the terrain write-back and region rebuild
  stage: pipeline order, work accounting, failure classes, resumability, the
  eight-dimension evaluation and the known gaps.
- `docs/version/README.md` — version history.
