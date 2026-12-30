# prism_world_sim 版本变更索引

按时间倒序列出 `docs/version/` 的版本变更文档，最新在上。

| 版本 | 摘要 | 文档 |
|---|---|---|
| v0.1.0 | 生态 ↔ 水文 ↔ 体素耦合：`plan_transport` 沿本 tick 流场搬运侵蚀质量（每跳 `settle_ratio` floor 就地沉积、无出边即出口、`max_hops` 到顶就地沉积），恒等式 `eroded == deposited + exported` 在整数域精确成立；沉积/冲刷经 `NutrientDelta` 驱动 `EcologyCell.fertility`，`cover = biomass/capacity` 反过来降低产流（`retained_water` 两次 floor）；反馈**延迟 1 tick** 使 tick 内依赖图成为 DAG，产流单调非增、覆盖单调非减；新增预算维度 `TickBudget.sediment_units`（`required_units = work + records`），超限 `SedimentBudgetExceeded` 且 `step` 快照回滚、状态逐位不变；`SimulationDelta` 字段不变（codec VERSION 仍 2），重放/逆放用同一纯函数重算养分 | [v0.1.0.md](v0.1.0.md) |
