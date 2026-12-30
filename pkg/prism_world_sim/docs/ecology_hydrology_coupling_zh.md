# 生态 ↔ 水文 ↔ 体素 耦合（prism_world_sim 0.1.0）

本文记录 M-coupling 的设计：侵蚀产生的物质如何影响植被分布，植被又如何反过来影响产流。
所有量都在整数域，无浮点、无 `HashMap` 迭代序依赖、无时间依赖；同输入两遍运行逐位相等。

## 1. 因果与时序

一个 tick 内部的阶段顺序是固定的，且每阶段只读前序阶段已经落地的状态：

```text
tick += 1
  ┌──────────────────────────────────────────────────────────────┐
  │ 1. routing（水文）                                            │
  │    for each source in BTreeMap 规范序:                        │
  │      available = water - outgoing                            │
  │      cover     = ecology.cover_at(source)   ← 上一 tick 末态  │
  │      retained  = retained_water(available, cover, ratio)     │
  │      available = available - retained                        │
  │      amount    = min(available, quarter, slope_limit, free)  │
  │      → FlowDelta                                              │
  ├──────────────────────────────────────────────────────────────┤
  │ 2. erosion（体素）                                            │
  │      removed = min(mass, water/cost, max_erosion, hardness+1) │
  │      → VoxelDelta / FragmentDelta，水源格水位 -= removed*cost  │
  ├──────────────────────────────────────────────────────────────┤
  │ 3. transport（纯函数 plan_transport，本 tick 记录 → 质量流）    │
  │      沿 from→to 边逐跳搬运 removed_mass                       │
  │      每跳 settle = carried*settle_ratio/65535 就地沉积         │
  │      无出边 → 出口；hops 到上限 → 就地沉积                     │
  │      → SedimentTransport（含 deposits/exports/nutrients）      │
  ├──────────────────────────────────────────────────────────────┤
  │ 4. nutrient → ecology（养分并入，生态转移）                    │
  │      fertility' = clamp(fertility - washed + deposited, 0..)  │
  │      potential  = (fertility'*moisture/65535)/growth_divisor   │
  │      after      = biomass + growth - crowding - stress        │
  └──────────────────────────────────────────────────────────────┘
```

因果图（箭头 = 影响方向，标注阶段编号）：

```text
体素质量/硬度 ──(2 erosion)──> 侵蚀质量 eroded
                                   │
                   (3 transport，用本 tick 的 1 号流场)
                                   ↓
                        沉积 deposited / 出口 exported
                                   │
                          (4 nutrient)
                                   ↓
                      fertility（沉积区↑、冲刷区↓）
                                   │
                          (4 ecology)
                                   ↓
                        biomass ──> cover
                                   │
              (1 routing，**下一 tick** 才可见)
                                   ↓
                      retained 水量 ──> available ──> 产流/流速
                                   │
                    (下一 tick 的 3 transport 又是一条新流场)
```

**反馈延迟 1 tick（关键决策）**：routing 读到的 `cover` 是**上一 tick 结束时**的生态状态。
如果同一 tick 内 routing 使用本 tick 的 ecology 结果，就会形成
`cover↑ → retained↑ → 产流↓ → 搬运↓ → 沉积↓ → …` 的同 tick 环路；整数迭代在
`settle_ratio` 与 `retention_ratio` 都取高值时可能逐 tick 放大。延迟一个 tick 后，
tick 内依赖图严格是 DAG：`routing → erosion → transport → nutrient → ecology`，
且生态的 cover 增长只会单调降低下一 tick 的产流，从而给出可断言的上界（见 §5）。

## 2. 守恒式与取整规则

记号（全部在同一 tick 的 `SedimentTransport` 上统计，单位 = 体素质量单位）：

| 符号 | 含义 |
|---|---|
| `eroded` | Σ `VoxelDelta.removed_mass`（本次进入搬运的总质量） |
| `deposited` | Σ `SedimentDeposit.mass` |
| `exported` | Σ `SedimentExport.mass`（流出活跃区/无出边的终点） |
| `routed` | 每跳沉积后继续下游的剩余质量之和 |

进入量 = 本 tick 侵蚀量（搬运不从上一 tick 结转悬移质，`inflow = 0`）。恒等式：

```text
(1) eroded == deposited + exported                 （每份 carried 只有两种归宿）
(2) eroded + routed == deposited + (routed + exported)  （全量账，防把 routed 混进沉积）
(3) Σ nutrients.removed == eroded  * nutrient_per_mass
(4) Σ nutrients.added   == deposited * nutrient_per_mass
```

（2）是（1）的代数重写，但两条都断言：若实现把「继续下游的质量」也算进 `deposited`，
（1）可能仍然成立而（2）会失败。测试中 `nutrient_per_mass = 1`，所以（3）（4）退化为
`Σremoved == eroded`、`Σadded == deposited`。

取整规则（全部 **向下取整 floor**，写在 `retained_water` / `plan_transport` 的文档注释里）：

- `covered = floor(available * cover / 65535)`，`retained = floor(covered * ratio / 65535)`。
  两次 floor 保证 `retained <= available`，且 `retained` 对 `cover` 单调非减。
- `settle = floor(carried * settle_ratio / 65535)`，然后 `carried -= settle`
  （**减去**沉积量而不是重复相乘），保证每跳沉积之和 `<=` 进入量，且
  `settle_ratio == 65535` 时全部就地沉积、`== 0` 时不沉积（全线出口）。
- `quarter = (available + 3) / 4`（既有语义，上取整四分之一，未改动）。
- 中间量在 `u64` 里算完再饱和回 `u32`（`saturate_u32`），不做浮点。

因此「进 = 出 + 沉积」在整数域**精确相等**，测试不需要容差。

## 3. 预算

新增维度 `TickBudget.sediment_units`：

- `TickBudget::new(work, output, dirty)` 仍可用，`sediment_units` 缺省 = `work_units`（后向兼容）。
- `TickBudget::with_sediment_units(work, output, dirty, sediment)` 显式设置。
- `BudgetUsage.sediment_units` 记录实际消耗；`BudgetLedger::sediment_remaining()` /
  `take_sediment(units)` 与既有 `can_take`/`take` 同一风格。

计费公式：

```text
work    = 1（每份被搬运的体素记录） + hops（每跳 1）
records = deposits.len() + exports.len() + nutrients.len()
required_units = work + records
```

fail-closed：`required_units > sediment_remaining()` → `Err(SimulationError::SedimentBudgetExceeded
{ required, limit })`。`step` 在启用耦合时先 `self.clone()` 拍快照，任何错误都
`*self = snapshot`，因此拒绝后的状态（含 `tick`）与调用前**逐位相同**。
预算检查位于 routing/erosion 之后、ecology 之前，不会留下「水已流、生态未更」的部分状态。

## 4. 可观察面

- `TickReport.coupling: Option<SedimentTransport>`：`eroded_mass` / `deposited_mass` /
  `exported_mass` / `routed_mass` / `hops` / `retained_water` / `required_units`，
  以及逐条 `deposits` / `exports` / `nutrients`（规范序）。
- `TickReport.dirty_regions` 追加运输触及格（deposit/export/nutrient）的并集包围盒
  （`Region::merge` 后 `expand(1)`），与既有水文/体素/生态脏区合并。
- `SimulationDelta` **字段不变**（仍 5 个），因此 `codec` 的 `VERSION` 保持 2，
  `persist` 的字段映射未改动。`apply_delta` / `reverse_delta` 用同一个纯函数
  `plan_transport` 重算搬运与养分：重放校验 fertility 的期望值，逆放用
  `nutrient_before` 反解；若正向 clamp 饱和导致不可逆，返回
  `SimulationApplyError::NutrientReversalSaturated { coord }`（不部分提交）。

## 5. 证据（真实数字）

`text/unit/coupling.rs`，9 个测试：

| 测试 | 断言 |
|---|---|
| `transport_conserves_eroded_mass_exactly` | 坡面 5 tick：每 tick `eroded == deposited + exported`，且 `Σremoved == eroded`、`Σadded == deposited`；总量 `eroded 34`、`deposited 13`、`exported 21` |
| `first_tick_transport_matches_the_hand_computed_plan` | tick 1：flow 31、eroded 8、deposited 2、exported 6、routed 6、hops 1；`deposits[0] = c1 mass 2` |
| `deposition_raises_fertility_and_washout_lowers_it` | 冲刷区 `fertility 1000 → 992`，沉积区 `1000 → 1002`（方向双向可断言） |
| `cover_reduces_runoff_monotonically_and_repeats_bit_for_bit` | cover 0/250/500/1000 ⇒ 产流 `1000/751/501/0`、`retained_water 0/999/1999/4000`；总水量恒 4000；两遍运行报告与世界逐位相等 |
| `feedback_loop_is_delayed_one_tick_and_bounded` | 10 tick：`flow` 单调非增、`cover` 单调非减、`deposited <= eroded`、`flow <= 4000`；首 tick 产流**恰为 1000**（用的是零覆盖），证明同 tick 反馈被延迟 |
| `transport_budget_rejects_the_tick_and_restores_state` | 首 tick `required_units == 6`；`limit = 5` 与 `limit = 0` 均 `Err(SedimentBudgetExceeded)` 且 `sim == snapshot`；`limit = 6` 准入并记账 6 |
| `coupling_ticks_replay_and_reverse_exactly` | 3 个耦合 tick：重放到达同一世界，逆放到初始世界（逐位相等） |
| `coupling_delta_codec_round_trip_is_stable_and_fails_closed` | `decode(encode(delta)) == delta`、再编码逐字节相等；篡改版本字节 ⇒ `Err(UnsupportedVersion)` |
| `coupling_dirty_regions_cover_the_transport_cells` | 每个 deposit 坐标都落在某个脏区内 |

## 6. 边界与未做

- 搬运模型是「沿本 tick 流场的有向链」近似：每个源格一条出边（既有 D8 语义），
  不做质量加权浓度、多路径分流或悬移质跨 tick 结转；`hops` 到上限即就地沉积。
- 唯一新增状态是复用 `EcologyCell.fertility`（既有字段，布局不变）；覆盖度 `cover`
  由 `biomass / capacity` 派生，不新增字段。
- 未接地形网格与 GPU 侧（`prism_world_gpu` 未改动），耦合只在 `prism_world_sim` 内部闭环。
