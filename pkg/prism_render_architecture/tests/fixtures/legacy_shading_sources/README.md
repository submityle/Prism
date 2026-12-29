# Legacy shading declaration fixtures (frozen oracle baseline)

These files are byte-for-byte copies of sources from the removed
`pkg/prism_render_scene` crate:

| Fixture | Original path | Git blob |
| --- | --- | --- |
| `graph.rs` | `pkg/prism_render_scene/src/shading/graph.rs` | `304d845e16a4fb87248141d1be861e78bae1a644` |
| `composition.rs` | `pkg/prism_render_scene/src/shading/composition.rs` | `10a31829abe62cf20e9f7d1b88a9187ffabd9af6` |
| `post_graph.rs` | `pkg/prism_render_scene/src/shading/post_graph.rs` | `a17285be600ae2a495d0a7572f68b26f152cb179` |
| `registered_source.rs` | `pkg/prism_render_scene/src/shading/resolve/registered_source.rs` | `75c5eaa3ef950a5292bc645d0aa5701e9f5b83f6` |
| `visibility_raster.wesl` | `pkg/prism_render_scene/src/shaders/visibility_raster.wesl` | `356e3eea130cb96fe33bb917f1027b9361097094` |
| `water_hybrid_gpu.rs` | `pkg/prism_render_scene/tests/water_hybrid_gpu.rs` | `76e558882f988c88bb6c2572002da5ac015fdd0b` |

Source commit: `6b1d6205cb` (the blob ids above are identical at the current
repository HEAD `6a200bdc4b`, so the frozen content is verifiable from either
commit).

## Why this exists

The legacy crate `pkg/prism_render_scene` is no longer a workspace member and is
being deleted. `pkg/prism_render_architecture/tests/scene_fabric_full_frame_acceptance.rs`
still needs the historical 31-pass inventory (8 fixed + 23 post passes) as a
stable reference, because the pass declarations themselves were removed with
the crate and no current production crate owns those names.

Three further files are frozen for the same reason: the gate ledger
`tests/fixtures/render_fabric_gate_matrix.tsv` keeps its evidence paths readable
after the crate is deleted, and `tests/render_fabric_acceptance.rs` reads every
evidence file and asserts that it still contains the recorded anchor. The
`graph.rs` copy is the same file already frozen above.

## Status

This is a **historical oracle baseline, not production code**. The files are not
compiled by any crate, must not be imported or copied back into a live crate,
and must not be edited. Changing them would silently rewrite the oracle the
acceptance test compares against; re-freezing requires a new commit plus an
update to this README with the new commit and blob ids.

`water_hybrid_gpu.rs` is a frozen test file, not a live test target: it lives
under `tests/fixtures/`, so `cargo test` never builds or runs it.
