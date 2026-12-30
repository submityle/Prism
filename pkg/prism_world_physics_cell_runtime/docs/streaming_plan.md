# Streaming load and eviction

Frame-scoped residency for physics cell data: a plan is derived from demand, the
plan is committed in one phase, and a failure publishes nothing. The layer lives in
`src/streaming.rs` and never depends on `prism_world`; it speaks the same
vocabulary (lane, priority, budget, deferral) so the world-side driver can adopt it
without a cycle.

## Frame protocol

```
begin_frame(tick) -> request(demand)* -> plan() -> apply(plan, source, sink) -> end_frame()
                                      \-> abort_frame()
```

* `begin_frame` requires a strictly increasing tick and no open frame.
* `request` merges repeated demand for one sector: the strongest priority wins, the
  smallest distance and the largest byte reservation are kept, and the merge is
  counted. Ten identical requests in one frame admit one load.
* `plan()` is a **pure function of the driver state**: `&self`, no counter, no
  reservation. Two calls with the same state return equal plans field for field.
* `apply()` fetches every payload first and only then publishes, so a frame either
  publishes its whole ready set or leaves the previous residency in place.
* `end_frame()` advances the tick the policy reads and drops the merged demand. A
  frame that demanded cells but published nothing is refused
  (`FrameNotApplied`); such a frame is closed with `abort_frame()`, which changes
  nothing. A frame with no demand may be closed directly.

## Load algorithm

1. Drop every demand that is already resident, so a resident cell is never reloaded.
2. Turn the rest into loads, marking `retry` for a sector that is already in flight.
3. Sort by `(priority rank, distance, sector)`. The sector makes the order total, so
   the sort is deterministic even for equal priority and distance.
4. Apply the load and in-flight ceilings: refuse (`Strict`) or move the tail into
   `deferred_loads` (`DeferExcess`).
5. Compute `need = resident_bytes + Σ expected_bytes` and evict until `need` fits.
6. Check the eviction ceiling and `work = loads * 2 + evictions * 1`.

Priority is `Critical` (distance `0`), `Near` (within the caller's near radius),
`Speculative` (beyond it), so the load order follows the observer without the
streaming layer knowing anything about the world.

## No hole

A physics query can only see published cells, and the host publishes one cell
atomically (stage everything, then commit once). Streaming adds three rules on top:

* a plan admits a cell only if its `expected_bytes` match the payload that arrives,
  so a short or long read is refused (`PayloadSize`) before any publish;
* `apply()` fetches everything before it publishes anything, so a mid-frame backend
  failure leaves the frame's residency untouched;
* `note_query(sector)` records that a query is reading a cell in this frame, and a
  queried cell is kept for at least the next tick. Querying a cell that is not
  resident returns `NotResident`, and querying one that is still in flight returns
  `Loading`, so a caller never receives a partial mesh silently.

Every frame in the tests asserts that each cell it queried answers with a revision,
never with an error (`text/unit/streaming_plan.rs`,
`text/integration/streaming_host.rs`).

## Eviction and references

One policy, three inputs, in this order of precedence:

1. a resident cell that the frame demands is never a victim;
2. a pinned cell (`pins > 0`) is never a victim;
3. a cell queried in the current tick is never a victim.

Candidates are ordered by priority descending, then `last_use` ascending, then
sector — priority first so speculative residency goes before critical residency,
LRU inside a priority band, sector to break ties. Every candidate that could not be
taken is reported in `deferred_evictions` together with its bytes, priority, and
`last_use`, so a caller can see which reference blocked progress.

When the plan still does not fit, the error names the cause: `EvictionBlocked`
(pins), `QueryLeaseActive` (a query lease in this tick), or the byte ceiling.
Eviction is passive: it makes room for something demanded, it never sweeps cells
that merely went unused. Lowering `max_bytes` between frames also evicts, because
the byte ceiling is enforced against the residency a plan would produce.

## Five budgets, all fail-closed

| Dimension  | Counts                                         |
| ---------- | ---------------------------------------------- |
| `Loads`    | loads admitted this frame                      |
| `InFlight` | in-flight cells after the frame                |
| `Bytes`    | resident bytes after the plan                  |
| `Evictions`| cells evicted this frame                       |
| `Work`     | `loads * 2 + evictions * 1`                    |

`BudgetPolicy::Strict` (the default) refuses the plan and names the dimension.
`BudgetPolicy::DeferExcess` degrades instead of refusing, but only for `Loads`,
`InFlight`, and `Work`; `Bytes` and `Evictions` stay strict because deferring a load
that has already been accounted for would let the residency cross the memory
ceiling. A refused plan mutates nothing: the driver fingerprint before and after a
refusal is identical, which the tests assert for all five dimensions.

## Determinism

Every collection the plan reads is kept sorted by sector (`residents`,
`in_flight`), every ordering key ends in the sector, and `plan()` allocates its
output in one pass over those sorted inputs. `PhysicsCellStreamingFingerprint`
renders the whole relevant state as one comparable value, and the tests run one
four-tick script twice and compare the plans and the fingerprint field for field.
The integration suite repeats this through a real `TerrainCollisionCellHost`.

## Honest boundaries

* A sink failure **mid-commit** cannot be rolled back: the host has no rollback.
  `PhysicsCellApplyError::Sink { error, applied }` reports how many sink operations
  succeeded and the driver state matches exactly that prefix; no cell is ever
  half-published. Zero-change guarantees cover every failure *before* the first
  publish (backend error, short read, budget refusal).
* `PhysicsCellHostSink` needs the manifest table, because a plan names sectors while
  publishing needs the authoritative manifest. A missing manifest is reported, not
  guessed.
* The layer tracks residency, not the world's own cell lifecycle; it must be driven
  by whatever owns the authoritative cells.
