# SDF 接触求解：堆叠稳定性与收敛判据

本文记录 `src/sdf/contact_cache.rs` 这一轮求解器改动的根因、实现、实测数字与边界。
场景证据在 `text/unit/sdf_stack_stability.rs`（由 `text/unit/sdf_contact_cache.rs` 的
`#[path = "sdf_stack_stability.rs"]` 挂载，未改 `Cargo.toml`）。

## 1. 根因：多点流形被重复修正

`position_pass` 原先把位置修正**按接触点**施加。一个盒-盒或盒-地面的 4 点流形描述的是
同一个分离量，按点修正等于把同一穿透修正 4 次：底面盒每 tick 被上抛 21 mm，触到
`max_correction_speed_m_s * dt` 的 66.7 mm/tick 上限后脱离接触自由落体，再落回、再被抛起，
与重力构成极限环。接触集因此在相邻 tick 间反复消失（实测 `report.contacts` 在
32/12/10/8/4 之间抖动），8 层塔 90 tick 内倾覆 179.6°、穿透 118 mm。

结论：这不是“迭代次数不够”。修复前把 `velocity_iterations` 从 8 加到 32、`position_rounds`
从 1 加到 8、`baumgarte` 降到 0.05、`penetration_slop_m` 置 0，都无法让塔站住。

## 2. 实现

1. `SolvePoint::correction_share`：一个流形里有 `k` 个见证点，每个点只花 `1/k` 的流形
   位置预算，`position_pass` 用 `baumgarte * depth * share` 计算修正量。
   `assign_correction_shares` 在 `solve()` 里、`build_order()` 之前按
   `(body_order(a), body_order(b), index)` 排序分组后写入 `1/group_len`。
2. `SdfSolveOrder::Support`（新，默认）：按见证点高度 `min(point_a.y, point_b.y)` 升序求解，
   同高按 `SdfContactKey` 破平。地面与堆底先解，载荷一个 sweep 就传到地面，不依赖 spawn 顺序。
   `Key`（v0.1.0 顺序）与 `Depth`（穿透降序）保留为可选项。
3. 默认 `velocity_iterations` 4 → 32、`max_iterations` 32 → 128：塔需要 ≥24 次/轮才能收敛；
   已有的 `convergence_impulse_tolerance` 早退保证静置单盒仍在第 1 个 sweep 就退出。
4. 报告新增 `max_residual_normal_speed_m_s`、`max_residual_tangent_speed_m_s`、
   `residual_settled`、`iteration_budget_exhausted`。
5. `SdfContactSolverConfig::max_work`（默认 1_048_576）+ `SdfContactCacheError::WorkBudgetExceeded`：
   `planned_work(active, config) = active * (velocity_iterations * position_rounds + position_rounds)`
   在 `wake_pass` 之前、世界尚未被写时预检。

## 3. 收敛判据（可断言的三态）

一次 `solve()` 结束时报告必然落在下列之一，判据都是显式的：

| 状态 | 判据 | 报告字段 |
| --- | --- | --- |
| 收敛（冲量） | 最后一个 sweep 的最大冲量变化 ≤ `convergence_impulse_tolerance` | `converged == true` |
| 收敛（残余速度） | `max(normal, tangent) ≤ residual_tolerance_m_s`（默认 1e-3） | `residual_settled == true` |
| 迭代耗尽 | 前两者都不成立且 `iterations_run >= max_iterations` | `iteration_budget_exhausted == true` |

冲量判据（1e-4 N·s）比残余判据（1 mm/s）严格得多：仍在传载的静置塔常常
`converged == false` 而 `residual_settled == true`，两者都如实报告，不用一个布尔值掩盖差别。
滑动接触因库仑锥不是等式，`residual_settled` 恒为 false，不会被误判成收敛。

## 4. 实测（默认配置，600 tick，`1/60 s`）

| 场景 | 顶面高度 (m) | 最大倾角 (°) | 最大速度 (m/s) | 水平漂移 (mm) | 最大穿透 (m) | 每 tick 最大 work |
| --- | --- | --- | --- | --- | --- | --- |
| 8 层塔 | 0.7421（理想 0.75） | 0.463 | 1.8e-3 | 6.05 | 4.5e-3 | 3168 |
| 20 盒金字塔 | 0.4469 | 0.388 | 3.3e-5 | 1.26 | 3.5e-3 | 13464 |

> v0.3.0 起朝向由 `SdfContactCache::solve` 自己积分（见
> `prism_world_sdf_orientation_design_zh.md`），上表是带朝向通道的数。与 v0.2.0
> 的零旋转基线（塔 0.7434 / 0.283° / 2.8e-3 / 3.81 mm / 6.3e-3）相比：塔的倾角与漂移
> 略增（+0.18°、+2.2 mm），速度与穿透反而更好；金字塔倾角、漂移、穿透全部更好。
> 塔的增量来自「盒子终于真的会转」：位置修正把一部分重叠换成绕接触点的转动，
> 8 层竖塔的每个接缝因此分到约 0.02° 的可恢复偏转，而穿透与残余速度同时下降，
> 说明多出来的倾斜是姿态在分摊接触误差，不是注入能量（末速度 1.8e-3 m/s 低于基线）。

- 静置漂移：塔 600 tick 累计 3.81 mm，第 120 tick 之后的最大瞬时漂移 6.43 mm，全程无侧向加速；
  库仑静摩擦锥内没有缓慢滑移。
- 收敛过程：塔在第 1 轮 32 个 sweep 内 delta 仍 > 1e-4，进入第 2 轮后 34 个 sweep 收敛
  （`converged == true`，work = 1184）。
- 斜面库仑对照（`y = 0.08 x`，μ = 0.5 / 0.02，30 tick）：
  μ = 0.5 静止位移 0.000 mm；μ = 0.02 下滑 75.84 mm、末速 0.2934 m/s，
  加速度 0.586726 m/s² 对解析值 0.586725 m/s²（相对误差 2e-6）。

## 5. 预算（三项都 fail-closed，拒绝时 tick 指纹不变）

| 预算 | 触发点 | 被拒错误（实测） |
| --- | --- | --- |
| 接触数 | `generate_boxes` 写世界之前 | `ContactBudgetExceeded { required: 32, limit: 31 }` |
| 迭代数 | `set_solver_config` / `validate` | `IterationBudgetExceeded { required: 12, limit: 11 }` |
| work | `solve` 的 `wake_pass` 之前 | `WorkBudgetExceeded { required: 396, limit: 395 }` |

## 6. 确定性与性能

- 顺序全部由排序键决定（`SdfContactKey`、`body_order`、见证点高度），没有随机数、没有
  `HashMap` 迭代序、没有浮点归约顺序依赖；同一场景两遍执行 60 tick，逐 tick 的世界与冲量
  指纹逐位相同。
- 单盒场景（300 tick 静置，4 接触点）work 对比：
  - 对改动前的默认策略（4 sweep / 3 轮 / Depth）：1920 vs 1920，比值 1.000，完全持平；
  - 对 v0.1.0 的 `shipped_solver(4)`（4 sweep / 1 轮 / Key / 无早退）：1920 vs 4800，比值 0.40。
  原因是早退在第 1 个 sweep 后就退出，提高的 sweep 上限只在真正需要的场景里才被花掉。

## 7. 边界

- `max_work` 是**最坏情况**预检，不会因为早退而放宽：一个本来会提前收敛的场景也可能被拒，
  此时应提高预算而不是依赖早退。
- `residual_settled` 只对静置接触有意义；滑动/翻滚场景它恒为 false，这是判据本身的定义。
- 位置修正仍然只改位置、不改朝向（`set_position` 语义未变），因此极深的斜向穿透不会在这一步
  产生旋转分离。
