# prism_physics_gpu 版本变更

按时间倒序。新增版本追加在顶部，历史条目不改写（`docs/CODE_RULES.md` §5.2.4）。

- [v0.1.0](./v0.1.0.md) — 2026-12-31 — 地形三角形接触的 GPU 通道（`terrain_contact`：`TerrainBox`/`TerrainTriangle`/`TerrainContactRequest`/`TerrainContactPlan`/`GpuTerrainContact`/`TerrainContactRuntime` 三策略路由与五种降级原因、12 变体 `TerrainContactError`、六张 buffer 的 fail-closed 字节预算）、整数孪生 `cpu_terrain_triangle_contacts`（与 `prism_world_physics_bridge::sdf::terrain_contact` 两族逐位同语义）、`shaders/terrain_contact.wgsl`（零浮点零原子、盒心帧 i64 双肢）
