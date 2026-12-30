# Terrain collision cells

Cell-level physics host for collision meshes exported by `prism_world_terrain`.
The host mirrors the SDF host lifecycle exactly: decode, validate, fully stage,
publish once, keep the previous snapshot on failure, and let residency be
evicted independently of the authoritative cell.

## Dependency direction

`prism_world_physics_cell_runtime` already depends on `prism_world_terrain`
(`pkg/prism_world_physics_cell_runtime/Cargo.toml`), and `prism_world_terrain`
does not depend on the physics crates, so adding the host introduces no cycle.
`cargo tree -p prism_world_terrain --edges normal` shows that crate pulls only
`libm` and `prism_world_stream`, and the inverse tree
`cargo tree -i prism_world_terrain` shows the edge
`prism_world_terrain -> prism_world_physics_cell_runtime` with nothing pointing
back, so there is no cycle.

The physics-side shape handed to consumers is
`prism_world_physics_bridge::SdfTerrainTriangles<'_>`, borrowed directly from
the decoded storage, so the crate needs no new bridge type and no copy.

## Wire format `PTCC` v1

All integers are little endian. `HEADER_BYTES = 160`, `CHECKSUM_BYTES = 4`.

| Offset    | Size | Field                                             |
| --------- | ---- | ------------------------------------------------- |
| 0..4      | 4    | magic `PTCC`                                      |
| 4..6      | 2    | version (`1`)                                     |
| 6..8      | 2    | flags (`0`)                                       |
| 8..12     | 4    | header bytes (`160`)                              |
| 12..16    | 4    | reserved (`0`)                                    |
| 16..24    | 8    | body bytes                                        |
| 24..32    | 8    | content hash (FNV-1a 64 over the wire stream)     |
| 32        | 1    | format (`0` soup, `1` heightfield patch)          |
| 33        | 1    | sector level                                      |
| 34..36    | 2    | reserved (`0`)                                    |
| 36..40    | 4    | vertex count                                      |
| 40..44    | 4    | triangle count                                    |
| 44..48    | 4    | patch segments                                    |
| 48..72    | 24   | sector x, y, z (`i64` each)                       |
| 72..80    | 8    | revision                                          |
| 80..112   | 32   | patch origin x, z and spacing x, z (`f64` each)   |
| 112..116  | 4    | patch side                                        |
| 116..120  | 4    | patch height count                                |
| 120..160  | 40   | reserved (`0`)                                    |

Body order: positions (`12` bytes per vertex), normals (`12`), triangle indices
(`12` per triangle, `u32` each), then patch heights (`4` per height). A trailing
CRC-32 (IEEE, reflected `0xedb8_8320`) covers the header and the body.

Encoding is deterministic: fixed field order, canonical triangle order, no
padding, no host-endian dependence.

## Decode order and fail-closed guarantees

1. Frame length, magic, version, flags, header size and reserved words.
2. Format/patch-field consistency (`patch` fields must be zero for soup).
3. Counts and `body_bytes` against the frame, `checked` arithmetic only.
4. The four codec limits, before any allocation.
5. CRC, then the manifest sector, then the content hash.
6. `preflight_body`: non-finite coordinates and out-of-range indices, walking
   borrowed slices only.
7. `try_reserve` + fill into the final streams, then `TerrainCollisionMesh::new`
   for the remaining mesh invariants.

Every path returns a typed error; nothing panics on hostile input. A payload
that fails any step publishes nothing and leaves the previous snapshot bit for
bit unchanged.

## Budgets

- `TerrainCollisionCodecLimits`: payload bytes, vertices, triangles, decoded
  bytes. Enforced on the frame before allocation.
- `TerrainCollisionResidencyBudget`: resident cells, bytes, triangles, vertices,
  aggregated across resident cells and checked before staging.
- `TerrainCollisionQueryBudget`: borrowed views handed to physics per load
  cycle; exhausted budgets return `BudgetExhausted` and can be reset with
  `reset_query_allowance`.

## Lifecycle

`SceneHost::load_cell` decodes, stages against the residency budget, calls the
downstream `SceneHost::load_cell`, and only then commits. `evict_derived_cell`
drops the mesh without touching the authoritative cell; `evict_cell` also
forwards the eviction. SDF and collision residency for the same sector are
independent: each decorator owns its own resident table over the same upstream
host.

## Evidence

- `text/unit/terrain_cell_collision.rs`: bit-exact soup/patch round trips,
  determinism, atomic publication, previous-snapshot preservation, revision
  staleness, derived eviction, the four residency and four codec budgets at
  `limit - 1`, query budget, sector mismatch, every truncation length, every
  single-bit flip of a valid frame, and malformed geometry.
- `text/integration/terrain_cell_collision_runtime.rs`: a real
  `export_collision` result crosses the wire into the host and borrows back out
  as `SdfTerrainTriangles`, and SDF plus collision residency coexist over one
  shared scene host.
