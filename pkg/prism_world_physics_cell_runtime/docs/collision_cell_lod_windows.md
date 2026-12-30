# Collision cells that carry LOD morph state and switch windows

`PTCC` v1 knew nothing about the two things the display side does to terrain:
the morph ladder (a coarse tile blended towards its parent chord by
`w = level / delta`) and the representation switch window (heightfield and Dual
Contouring resident at the same time while the answer is `max(A, O)`). Physics
therefore kept answering from the geometry of the previous LOD or the previous
representation, which is exactly the "step into air" frame.

This layer closes that gap inside the collision cell itself. It does **not**
re-derive the morph, the switch predicate or the deviation bound: those stay in
`prism_world_terrain` (`MorphWeight`, `CollisionMorphMode`, `CollisionLodState`,
`CollisionSwitchState`, `SwitchAnswer`) and this crate imports them.

## Wire format `PTCC` v2

All integers little endian. `HEADER_BYTES = 192`, `CHECKSUM_BYTES = 4`,
`CODEC_VERSION = 2`. Offsets `0..160` are unchanged from v1; the phase block is
new:

| Offset | Size | Field                                                     |
| ------ | ---- | --------------------------------------------------------- |
| 160    | 4    | target morph level                                        |
| 164    | 4    | target morph delta                                        |
| 168    | 4    | target `local_q32`                                        |
| 172    | 1    | target representation tag (`1` heightfield, `2` DC)       |
| 173    | 1    | phase tag (`0` stable, `1` transitioning)                 |
| 174    | 1    | outgoing representation tag (stable: `0`)                 |
| 175    | 1    | reserved, must be `0` when transitioning (stable: `0`)    |
| 176    | 4    | outgoing morph level (stable: `0`)                        |
| 180    | 4    | outgoing morph delta (stable: `0`)                        |
| 184    | 4    | outgoing `local_q32` (stable: `0`)                        |
| 188    | 4    | reserved, must be `0`                                     |

`local_q32` is not a free number: it is `MorphWeight::local_q32(level)`, that is
`level << (32 - delta)`. Decoding recomputes it from the level and delta it just
read and refuses the payload when the two disagree, so the three fields can never
drift apart and the low `32 - delta >= 24` bits of the word are always zero.

The body is unchanged (one mesh per payload). A transitioning payload therefore
carries the **target** geometry plus the **declarations** of both sides; the
outgoing geometry is the payload that was resident before the window opened.
This mirrors `CollisionSwitchState::active` not being an `Option`: there is
always one payload that can answer.

## Fail-closed decode

`parse_phase` runs after the v1 header checks and before any body decision, and
every rejection happens before the first allocation:

1. target tag / level / delta / `local_q32` → `UnknownRepresentation`,
   `MorphLevel`, `LocalWeightMismatch`.
2. stable tag with a non-zero outgoing block → `ReservedNotZero`.
3. transitioning tag with a non-zero reserved byte → `ReservedNotZero`.
4. equal target and outgoing sides → `DegenerateTransition`.
5. any side whose `governs_lattice()` disagrees with the payload format
   (`heightfield` ⇔ patch, `dual-contouring` ⇔ soup) →
   `RepresentationFormatMismatch`.

`TerrainCollisionCellSnapshot::new` is fallible for the same reason: an
in-memory snapshot cannot hold a phase that `encode_cell_payload` would refuse to
emit, so the decoder and the constructor agree by construction.

## Residency: two slots, one commit

A resident cell is `{ target, outgoing: Option<..> }`. `stage` computes the
usage of the union *before* the downstream scene is asked to do anything, so a
refusal leaves the previous snapshot, the byte counters and the downstream
authority untouched. `commit` then moves the previous target into `outgoing`
only when the new phase is a window; publishing a stable snapshot closes the
window and drops the outgoing side in the same step.

Consequences, each with a test:

* during a window `resident_bytes` is exactly the sum of both sides, and
  `transition_bytes()` is exactly the outgoing side;
* `settle()` zeroes the outgoing side and returns the dropped `CollisionSide`;
* a window that does not fit is **refused**, never paid for by evicting the cell
  it is replacing — `Degraded` and `ResidentByteBudgetExceeded` are the two
  explicit answers, and both keep the old geometry answering.

`height_at` returns terrain's `SwitchAnswer` verbatim: `Both` while both sides
cover the point, `Degraded` while a window is open but only one side answers,
`Single` otherwise, and the height is the supremum of the sides that answered.

## Streaming: demanding a LOD tier

`PhysicsCellDemand` gains `lod: CollisionLodRequirement` (`Any` by default, so
every existing constructor call keeps working, plus `with_lod`). With
`Exact(phase)`:

* `plan` treats a resident cell as satisfying the demand only when the recorded
  phase `contains` the wanted target and, when the requirement names one, the
  wanted outgoing side too. A different tier therefore reloads the cell even
  though the sector is resident.
* the demanded sector is already a non-victim in the eviction loop, so the tier
  that is still serving can never be evicted to make room for the tier that is
  in flight. When the bytes still do not fit, `plan` fails with
  `PhysicsCellBudgetError::Bytes { required, limit }`.
* `apply` reports `degraded: Vec<PhysicsCellDegradedCell>` naming, per sector,
  the wanted phase and what is actually serving. A frame whose target is still in
  flight answers `wanted = the missing window`, `serving = the resident phase`,
  and nothing is published.

## Budgets

`TerrainCollisionResidencyBudget` grows from four to six dimensions:
`max_transition_bytes` (bytes held by outgoing sides) and `max_morph_samples`
(lattice samples owned by resident heightfield geometry). Both are checked in
`stage`, in the order cells → vertices → triangles → bytes → transition →
samples → allocation, and each is refused one below the value it admits.

## Zero copy and determinism

The host never clones a mesh: `views()` hands out the two borrowed
`TerrainCollisionCellView`s, and the mapped path keeps every stream pointer
exactly where the resident payload put it (pointer distance `0`, the existing
assertion posture). Two runs over the same input produce identical payload bytes,
identical counters and identical `height_at` bits, and the phase fingerprint is
part of the streaming fingerprint.

## Measured evidence

| Evidence | Number |
| -------- | ------ |
| Switches, every one a real move, stride 3 on a ladder of 8 | 100 |
| Queries issued during the switches | 1600 |
| Failed answers / `h_collision < h_display` points | 0 / 0 |
| Window points where the outgoing side is strictly higher (so dropping it would sink the player) | 148 of 400 |
| `resident_bytes` per side / during a window / after `settle` | 348 / 696 / 348 |
| `transition_bytes` during a window | 348 |
| Morph samples per side / during a window | 9 / 18 |
| Phase block single-bit flips refused | 256 of 256 |
| Truncation lengths refused | 544 of 544 |
| Residency dimensions that refuse at minus one | 6 of 6 |

## Boundaries

* The morph weight is carried, validated, matched and fingerprinted, but the
  lattice is **not** re-blended geometrically: `build_collision_lod` in
  `prism_world_terrain` already bakes the blended seam row, and duplicating it
  here would give two sources of truth for the same surface. A window therefore
  serves the union of the two payloads' geometry, which is the conservative
  answer the switch contract is stated in terms of.
* One payload carries one mesh, so a window's outgoing side references the
  previously resident payload rather than a second mesh inside the same frame.
* No `prism_world_terrain` API was added or changed. `TerrainCollision` still has
  no public constructor from decoded streams, so the lattice sampler here reads
  the payload's own patch view (`segments`, `side`, `heights`) with the
  documented two-triangle split along the `h10`-`h01` diagonal; the switch
  evidence compares the residency supremum, not sampler fidelity.
