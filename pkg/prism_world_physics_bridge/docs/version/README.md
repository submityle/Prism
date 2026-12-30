# prism_world_physics_bridge 版本变更

按时间倒序。新增版本追加在顶部，历史条目不改写（`docs/CODE_RULES.md` §5.2.4）。

- [v0.3.0](./v0.3.0.md) — 2026-12-31 — 朝向积分与转动动力学闭环（`sdf::orientation` / `integrate_orientations` / `position_pass` 转角 / 转动刚体预算 `OrientationBudgetExceeded`），球在斜面上的加速度与 `g sinθ/(1+I/(m r²))` 对齐（`text/unit/sdf_contact_cache.rs` 3 项）
- [v0.2.0](./v0.2.0.md) — 2026-12-31 — 提交屏障按子步记账（`SdfSubStepId` / `SdfSubStepTicket` / `commit_frame` / `step` / `finish_frame`）、物理每子步一整步、第四项预算 `SubSteps`（`text/unit/sdf_ecs_substeps.rs` 8 项）
- [v0.1.0](./v0.1.0.md) — 2026-12-30 — SDF 宽相位候选集（`sdf::broad_phase`）、跨 tick 持久接触与摩擦暖启动（`sdf::contact_cache`）
