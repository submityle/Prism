# prism_anim_acceptance

Acceptance evidence for the Prism animation engine: a harness that measures the
design's §17 performance budgets, §19 FX arithmetic and §25 gate behaviour, and
prints one table a reviewer can read.

This crate is **not** part of the engine and nothing in the engine imports it.
Its only job is to make "the animation engine meets its budget" a number
instead of a claim.

## Running it

```bash
# the report (must be a release build — debug timings are 5–10x slower)
cargo run --release -p prism_anim_acceptance --bin anim_report

# the harness's own tests: smoke run of every metric plus the two hard gates
cargo test -p prism_anim_acceptance
```

The binary prints the table, a pass/fail/info tally, and exits `1` when at least
one budget is missed so the report can gate CI. A `FAIL` row is a measurement,
not a crash: read the verdict column.

## What is measured

| metric | workload |
|---|---|
| `evaluate_hero` | one 60-joint character through `3-clip blend → additive → mask → inertialize → output`, 600 frames, median and p99 |
| `evaluate_48_npc` | 48 evaluators of that same graph at 48 phase offsets, one frame of the crowd, median and p99 |
| `compress_decode` | Q1 encode of a 60-joint, 30 s, 30 fps clip, then whole-stream decodes timed repeatedly |
| `compress_encode` | the same clip encoded end to end (reported, no design budget) |
| `mm_query` | one `k = 8` query against a 20 000-frame, 48-component motion-matching database, 200 queries |
| `ik_two_bone` | `TwoBoneIk::solve`, per call |
| `ik_foot` | `FootPlacement::solve`, per call |
| `determinism_300` | 300 frames replayed twice through fresh evaluators, hashed |
| `fx_blend_sum` | §19 FX-04 blend-weight arithmetic over 5000 random trials |

## Budgets and a measured run

Budgets come from the design; the numbers below are one run of this harness on
one machine (release build, Apple Silicon, **machine load average 10–22** from
unrelated processes — see the caveats). Re-run before quoting them anywhere.

| metric | budget | measured (median) | verdict |
|---|---|---|---|
| `evaluate_hero` | ≤ 120 µs/frame | 8.2 µs (p99 26–59 µs) | PASS |
| `evaluate_48_npc` | ≤ 900 µs/frame | 429–466 µs (p99 1.1–5.7 ms) | PASS |
| `compress_decode` | ≥ 30 clip-s/s | 5 900–10 700 clip-s/s (4–8 MiB/s, 10–19 M joint-frames/s) | PASS |
| `compress_encode` | — | 2.0–3.9 clip-s/s (7.8–14.7 s for the 30 s clip), ratio 115x, worst error 0.299° | info |
| `mm_query` | ≤ 150 µs/query | 127–131 µs (p99 234–777 µs) | PASS, marginal |
| `ik_two_bone` | — | 57–158 ns/call | info |
| `ik_foot` | — | 9–25 ns/call, correction 0.0200 applied | info |
| `determinism_300` | bit-identical | identical, `0xb1577e725cb3ad1d` both replays | PASS |
| `fx_blend_sum` | ≤ 1e-5 | max \|Σw − 1\| = 2.38e-7 | PASS |

Notable: `mm_query` sits at ~85 % of its budget, so it is the metric closest to
failing on a slower machine or with a colder allocator. `compress_decode` is
two orders of magnitude inside its budget, which suggests 30 clip-s/s was set
for streaming with I/O, not for in-memory decode.

## What the numbers exclude, and why

* **Crowd LOD.** `evaluate_48_npc` runs the *hero* graph for all 48 characters;
  it does not apply §16's LOD or URO. The 900 µs budget assumes mixed LOD, so
  the reported number is the worst case ("everybody is a hero"), which is why
  it is worth printing: the gap between it and the budget is the headroom the
  LOD system has to buy.
* **Foot placement.** `ik_foot` times `FootPlacement::solve` only. It excludes
  `ModelSpace::from_pose` (the rig is evaluated once per frame, not once per
  foot) and `FootPlacement::apply` (the write happens once per corrected foot).
* **Compression.** `compress_decode` times a whole-stream decode, so it
  includes header parsing, page CRC checks and curve reconstruction. That is
  the cost a streaming loader pays, not the cost of sampling one bone.
* **IK inputs.** Both IK kernels are called with inputs that change between
  calls. A solver called with identical arguments in a loop is loop-invariant
  and may be hoisted out by the optimiser entirely; the varying input is what
  keeps the measurement honest rather than decorative.

## Determinism and the blend invariant

These are the only two hard gates, because they do not depend on the machine:

* `determinism_300` builds two fresh evaluators, runs the same 300-frame
  timeline through each, and hashes every pose's translation, rotation and
  scale bit patterns with a chained 64-bit FNV-1a. Equal hashes are the
  evidence for REL-04/REL-05.
* `fx_blend_sum` checks two independent statements: an 8-way blend with
  normalised random positive weights must report a consumed total of one and
  reproduce `Σ wᵢ · poseᵢ`; and a 1D blend-space pick must produce two weights
  summing to one whose blended result equals a plain lerp between the two
  bracketing poses. The tolerance is 1e-5; the measured worst case is 2.4e-7.

`tests/report.rs` asserts both strictly; no test asserts a timing threshold.

## Caveats

* **Timing is machine- and load-dependent.** The measured runs above happened
  on a box with a load average of 10–22 from unrelated work. Medians were
  stable across runs; p99 values moved by an order of magnitude (hero p99
  26 µs → 59 µs, crowd p99 1.1 ms → 5.7 ms). p99 only means something on an
  otherwise idle machine.
* **The smoke configuration is not the report.** `Options::smoke()` uses tiny
  sample counts and a 2 s clip so the test suite stays cheap. It proves the
  harness is wired up; it does not reproduce the numbers above.
* **Measurement, not proof.** A `PASS` here is evidence from one build on one
  machine. It is not a guarantee for another target.
