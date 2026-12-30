# prism_world_sim 版本变更索引

按时间倒序列出 `docs/version/` 的版本变更文档，最新在上。

| 版本 | 摘要 | 文档 |
|---|---|---|
| v0.1.0（含生物群系/植被覆盖场） | 在气候场之上追加确定性群系梯级与植被覆盖场：`classify(气温/降水/海拔/坡度)` 固定梯级首匹配出 10 类群系（并列规则写死：冷带先于湿地、冰原严格、高山需海拔与坡度同时达标），`base_cover` 沿温度带与降水带单调非降；覆盖 `cover = apply(apply(min(base+vigor,65535), slope_share), suitability)` 结构性落在 `0..=65_535`，坡度 2 m/格以上压到 0；覆盖率经 `growth_gate = blend(growth_gain, cover)` 乘进生态潜在增长，植被读上一 tick 末态生态、生态读当 tick 植被，故双向耦合仍无同 tick 环；`growth_gain = 0` 时 gate 恒为 65_535，生态结果逐位等于旧基线；新增四维 fail-closed 预算（cells/work/entries/output_bytes，推导前准入、越界零写入）；`TickReport.vegetation` 暴露 `biome/cover/gate`，`encode()` 字节数等于预算口径 | [v0.1.0.md](v0.1.0.md) · [群系/植被设计](../biome_vegetation_field_zh.md) |
| v0.1.0（含气候/季节场） | 在既有耦合上追加确定性气候场：`phase_for_tick = tick*step mod 360_000` 驱动四季（无时钟/随机），气温 `mean(lat) - lapse(alt) + amp(lat)*cos(phase±180°)`、降水按纬向 knot 曲线 × 季节因子 0.25–0.75 再按海拔干燥；三系数 `runoff/erodibility/suitability` 经 `blend(gain, raw)` 接入产流、侵蚀、植被适宜度，`gain=0` 时任一处 `apply_coefficient(x, 65535) == x` 故气候冻结逐位等于旧基线；气候只依赖 `(config, tick, coord)`，不新增同 tick 环，既有 cover 延迟 1 tick 不变；新增三项 fail-closed 预算（cells/work/entries，采样前准入、越界零写入）；`TickReport.climate` 暴露均温/总降水/季节索引 | [v0.1.0.md](v0.1.0.md) · [气候设计](../climate_season_field_zh.md) |
| v0.1.0 | 生态 ↔ 水文 ↔ 体素耦合：`plan_transport` 沿本 tick 流场搬运侵蚀质量（每跳 `settle_ratio` floor 就地沉积、无出边即出口、`max_hops` 到顶就地沉积），恒等式 `eroded == deposited + exported` 在整数域精确成立；沉积/冲刷经 `NutrientDelta` 驱动 `EcologyCell.fertility`，`cover = biomass/capacity` 反过来降低产流（`retained_water` 两次 floor）；反馈**延迟 1 tick** 使 tick 内依赖图成为 DAG，产流单调非增、覆盖单调非减；新增预算维度 `TickBudget.sediment_units`（`required_units = work + records`），超限 `SedimentBudgetExceeded` 且 `step` 快照回滚、状态逐位不变；`SimulationDelta` 字段不变（codec VERSION 仍 2），重放/逆放用同一纯函数重算养分 | [v0.1.0.md](v0.1.0.md) |
