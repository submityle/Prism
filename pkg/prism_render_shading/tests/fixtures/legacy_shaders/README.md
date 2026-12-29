# Legacy shader oracle fixtures (frozen)

These files are **not production shaders**. They are a frozen snapshot of the
retired `pkg/prism_render_scene` renderer, kept only so that parity tests can
compare the new shading/material pipeline against the previous implementation.

* **Frozen on:** 2026-12-29
* **Frozen from:** `pkg/prism_render_scene` at git `HEAD` = `6a200bdc4b`
  (the last commit before that crate is deleted)
* **Copied with:** `git show HEAD:<path>` — byte-for-byte, no reflowing,
  no numeric edits, no comment rewrites

The production shaders live in `pkg/prism_render_app/src/shaders/` and are
registered by `pkg/prism_render_app/build.rs`. Nothing in this directory is
compiled into a shipping shader package; it is test-only oracle material.

## Why these files exist

The pre-refactor parity tests used the legacy crate's shader sources directly as
their "known good" reference. Deleting that crate would have destroyed the
reference, so the fixtures with durable test value were handed over to the new
owning crate (`prism_render_shading`) before removal. Every fixture here is
consumed by at least one test; the closure below is exactly what the WESL
linker needs, no more.

## Namespace convention

This directory is treated as **one standalone WESL module root** named
`legacy_shaders`. Consequently:

* every `import` inside these files reads `legacy_shaders::<module>::{...}`
  (previously `prism_render_scene::shaders::<module>::{...}`);
* the harness in
  `pkg/prism_render_material_gpu/tests/wesl_support/mod.rs` registers each file
  as `legacy_shaders::<module>`;
* test code that matches a mangled symbol's originating module uses the same
  `legacy_shaders::<module>` identity.

`import bevy_render::maths::affine3_to_square` is intentionally left alone: it
belongs to a different package and is still resolved from
`crates/bevy_render/src/maths.wesl`.

## Inventory

### Directly targeted oracle fixtures

| File | Role |
| --- | --- |
| `brdf.wesl` | Core BSDF closures; the surface-sample type and lobe entry points other fixtures import. |
| `clearcoat.wesl` | Clearcoat lobe evaluation, compared against the CPU reference adapter. |
| `cloth.wesl` | Cloth/Charlie/sheen lobe set used by the albedo-table parity test. |
| `dynamic.wesl` | Dynamic (animated) parameter channels applied on top of a resolved surface. |
| `dynamic_mask.wesl` | Dissolve mask/coverage computation; mirrored by `text/unit/material_coverage.rs`. |
| `glint.wesl` | Glint (microfacet sparkle) lobe used by the glint parity test. |
| `lobe_sampling.wesl` | Importance sampling / lobe selection; compared against the CPU lobe sampler. |
| `measured_brdf.wesl` | Measured-BRDF table lookup layer. |
| `measured_lobe.wesl` | Measured lobe evaluation on top of `measured_brdf`. |
| `shading_resolve.wesl` | The old resolve entry template; analysed statically for surface assembly order. |
| `surface.wesl` | `SurfaceSample` / geometry record definition; also the ABI mirror checked by `material_header_abi.rs`. |
| `registered_source.rs` | The legacy finite registered-response catalogue linker, included via `#[path]` as the production linker under test. |

### Transitive dependency closure

Copied because the fixtures above import them and the WESL linker must resolve
every reachable module while keeping this directory self-contained:

`tangent.wesl`, `lighting.wesl`, `gpu_scene.wesl`, `subsurface.wesl`,
`hair.wesl`, `water.wesl`, `shadow.wesl`, `specular_aa.wesl`, `thin_film.wesl`,
`lobe_budget.wesl`

## Consumers

* `pkg/prism_render_material_gpu/tests/wesl_support/mod.rs`
* `pkg/prism_render_material_gpu/tests/{measured_brdf,dynamic_channels,resolve_surface_order,registered_response,lobe_sampler,glint,albedo_table,dynamic_boundary}_gpu_parity.rs`
* `pkg/prism_render_shading/text/unit/material_coverage.rs`
* `pkg/prism_render_shading/src/reference_pt_adapter.rs`
* `pkg/prism_render_material/tests/material_header_abi.rs`

## Maintenance rule

Do not edit these files to make a new test pass. They are a historical oracle:
if a parity test disagrees with them, either the new implementation regressed or
the expectation moved — record that decision in a document, do not silently
adjust the fixture. When the last parity test retires, delete this directory
along with it.
