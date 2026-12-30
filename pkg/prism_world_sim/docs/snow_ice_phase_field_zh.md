# 积雪场与水体相态（cryosphere）设计

- 影响 crate：`prism_world_sim`（crate-local）
- 里程碑：积雪累积 / 融化（雪水当量进产流）× 水体冻结 / 融冰（`liquid + ice` 守恒）× 四处整数乘性耦合
- 对照实现：`src/cryosphere.rs`、`src/sim.rs`、`src/hydrology.rs`、`src/ecology.rs`
- 测试证据：`text/unit/cryosphere.rs`（9 个用例）

## 1. 为什么单独一层

积雪与冰都是**水体相态**，它们既不产生新的守恒量，也不改变 `eroded == deposited + exported`
这条物质链，只改变四件事：

1. 降水在低温格子上先落成雪，暂存在雪盖里，不立即进产流；
2. 雪盖融化的**雪水当量**补给 `route` 的 `available`；
3. 雪盖对 `erode` 的可侵蚀量做覆盖保护，冰盖对 `route` 的下泄与 `transport` 的沉降做相态修正；
4. 雪 / 冰覆盖削减 `ecology` 的 `suitability`。

因此本层被实现为**纯函数计划 + 一次性应用**：

```text
plan_snow(config, climate, previous_pack, hydrology, region) -> SnowPlan   // 只读
budget.snow.admit(plan.requirement)?                                       // 计数前先拒绝
apply(plan)                                                                // 唯一写入点
```

`SnowPlan` / `IcePlan` 在被接纳之前不写任何字段，所以「预算不足」与「计划非法」都不可能留下半状态。

## 2. 整数规则

### 2.1 常量（全部为编译期字面量）

| 常量 | 值 | 含义 |
| --- | --- | --- |
| `SNOW_DEPTH_PER_PRECIPITATION` | `10` | 1 mm 降水 → 10 mm 雪深（雪/水比 10:1） |
| `SNOW_DENSITY_Q16` | `6_553` | 雪深 → 雪水当量的密度比（约 0.1） |
| `SNOW_ACCUMULATE_BELOW_MDEG_C` | `0` | 默认累积温度阈值 |
| `SNOW_MELT_ABOVE_MDEG_C` | `20_000` | 默认融化温度阈值 |
| `SNOW_MELT_PER_TICK` | `120_000` | 满斜坡时每 tick 可融雪深 |
| `SNOW_MELT_SPAN_MDEG_C` | `40_000` | 融化斜坡跨度 |
| `SNOW_PROTECTION_GAIN` / `SNOW_PROTECTION_DEPTH` | `49_152` / `20_000` | 覆盖保护增益与参考雪深 |
| `SNOW_SUITABILITY_GAIN` / `SNOW_SUITABILITY_DEPTH` | `32_768` / `10_000` | 生态削减增益与参考雪深 |
| `ICE_FREEZE_RATIO` / `ICE_THAW_RATIO` | `16_384` / `32_768` | 每 tick 冻结 / 融冰比例 |
| `ICE_LOCK_GAIN` / `ICE_SETTLE_GAIN` / `ICE_SUITABILITY_GAIN` | `32_768` | 下泄 / 沉降 / 生态增益 |
| `ICE_FREEZE_BELOW_MDEG_C` / `ICE_THAW_ABOVE_MDEG_C` | `0` / `20_000` | 默认冻结 / 融冰温度阈值 |

### 2.2 累积与融化

```text
累积（temp < accumulate_below 且 precipitation > 0）：
  accumulated = precipitation_mm * SNOW_DEPTH_PER_PRECIPITATION        // saturating
融化（temp > melt_above 且 depth > 0）：
  span        = min(temp - melt_above, SNOW_MELT_SPAN_MDEG_C)
  ramp        = span * 65_535 / SNOW_MELT_SPAN_MDEG_C                  // 0..=65_535
  planned     = apply_coefficient(SNOW_MELT_PER_TICK, ramp)
  melted      = min(planned, depth, depth_for_water(capacity - water))  // 容量夹紧
  melt_water  = apply_coefficient(melted, SNOW_DENSITY_Q16)
  depth      -= melted
```

`depth_for_water(water) = water * 65_535 / SNOW_DENSITY_Q16`，是 `melt_water` 的整数反函数，
所以「融化不会把格子灌到容量以上」与「雪水当量恰好是深度的密度份」这两件事同时成立。

### 2.3 相变

```text
冻结（temp <= freeze_below 且 water > 0）：
  frozen = apply_coefficient(water, freeze_ratio).min(water)
  water -= frozen;  ice += frozen
融冰（temp >= thaw_above 且 ice > 0）：
  wanted = apply_coefficient(ice, thaw_ratio).min(ice)
  thawed = wanted.min(capacity - water)          // 容量夹紧
  ice -= thawed;  water += thawed
```

两条分支都只搬运整数，且搬运量对源侧向下取整，因此**总水量逐位不变**：
`before.water + before.ice == after.water + after.ice`（`IceDelta` 的编解码也断言这一点）。

### 2.4 三个系数与恒等性

```text
depth_coefficient(depth, reference, gain) =
    depth == 0 || reference == 0 || gain == 0 -> NEUTRAL (65_535)
    else NEUTRAL - apply_coefficient(share, gain)   where share = depth*65535/reference

snow_protection(depth, gain) = depth_coefficient(depth, SNOW_PROTECTION_DEPTH, gain)
snow_suitability(depth, gain) = depth_coefficient(depth, SNOW_SUITABILITY_DEPTH, gain)
ice_coverage(water, ice)     = ice == 0 || total == 0 -> 0, else ice*65535/total
drain_coefficient(water, ice, lock_gain) =
    ice == 0 || lock_gain == 0 -> NEUTRAL, else NEUTRAL - apply_coefficient(coverage, lock_gain)
ice_suitability_at(water, ice, gain) = NEUTRAL - apply_coefficient(coverage, gain)
settle_ratio_with_ice(settle_ratio, coverage, gain) =
    coverage == 0 || gain == 0 -> settle_ratio（原值，不做任何算术）
    else min(settle_ratio + settle_ratio*apply_coefficient(coverage, gain)/65535, 65_535)
```

`apply_coefficient(x, 65_535) == x` 对任意 `x` 成立，所以：

- 雪盖为空（`depth == 0`）⇒ 保护/生态系数都是 `NEUTRAL`；
- `SnowConfig::frozen()` / `IceConfig::disabled()` 把 gain 与 ratio 全部置 0
  ⇒ 所有系数恒等，且 `plan_snow` / `plan_ice` 不产生任何 entry；
- `settle_ratio_with_ice` 在无冰时**返回入参本身**，与 `WeatherRatio::is_identity()`
  同款的「结构恒等」技巧：恒等分支里没有任何乘除法，因此不存在舍入。

## 3. 耦合点

| 阶段 | 位置 | 改动 |
| --- | --- | --- |
| `route` | `hydrology.rs` `HydrologyField::route` | ① 融雪水先由 `plan_snow` 记入 `hydrology`（本 tick 可用）；② 计算出 `amount` 后再乘 `drain_coefficient(source.water, source.ice, lock_gain)` |
| `erode` | `sim.rs` `WorldSim::erode` | `removable = apply_coefficient(payable, erodibility)` 之后再乘雪保护系数，并 `.min(payable)` 夹紧 |
| `transport` | `hydrology.rs` `plan_transport_with_covers` | 目的格沉降比例改为 `settle_ratio_with_ice(settle_ratio, coverage(destination), gain)`（河道替换之后再做一次替换） |
| `ecology` | `ecology.rs` `EcologyField::update` | `potential` 依次乘雪 `suitability` 与冰 `suitability` |

因果顺序（沿用既有约定，闭环宽 1 tick）：

```text
climate → vegetation → weather → river
  → snow(plan/admit/apply, 融雪进 water)
  → route(读上一 tick 生态 cover + 本 tick 冰相)
  → erode(雪保护)
  → transport(冰沉降)
  → ecology(雪/冰 suitability)
  → ice(plan/admit/apply)        // 相变最后，只读已定稿的量
```

`erode` / `transport` / `ecology` 读的冰覆盖来自 tick 起点的 `water + ice`（相变在最后），
所以相态反馈不与它自己同 tick 成环。

## 4. 预算

`CryosphereBudget { max_cells, max_work, max_entries }`，`from_work_units(work, records)`
按 work 推导，`admit(requirement)` 按 **Cells → Work → Entries** 的固定顺序返回第一个越界维度。
`TickBudget` 新增 `snow` / `ice` 两个维度（`with_snow_budget` / `with_ice_budget` 可覆盖），
`BudgetUsage` 新增 `snow` / `ice` 需求计数。断言方式：同一场景把预算砍到 `requirement - 1`，
必须得到 `SnowBudgetExceeded` / `IceBudgetExceeded`，且 `current_tick() == 0`、雪场/水体/体素/生态
逐位不变。

## 5. 报告与重放

`TickReport.snow: Option<SnowReport>` 与 `TickReport.ice: Option<IceReport>` 在相变**写入之后**
采样，统计累积量、融化量、雪水当量、冻结量、融冰量与 `liquid + ice` 总量。

`SimulationDelta` 新增 `snow_deltas` / `ice_deltas`（`codec` `VERSION` `2 → 3`）：

- `apply_delta` 从记录本身重建雪深与相态：先校验 `before_depth_mm` 与本地雪场一致、
  `before + accumulated - melted == after`，再把 `melt_water` 记入水量调整表，使后续 flow / erosion /
  moisture 重算用的是「融雪之后」的水；
- `reverse_delta` 先回滚水量调整，再用 `before_ice` / `before_depth_mm` 复原相态与雪盖。

两条路径都只信记录、不重跑 `plan_*`，所以 replay 与正演逐位一致。

## 6. 实测数字（`text/unit/cryosphere.rs`）

| 场景 | 数字 |
| --- | --- |
| 赤道海平面 20 个冷 tick（`SnowConfig::new(30_000, 30_000, 120_000)`，9_000 mm/tick） | 雪深 `1_800_000` mm，雪水当量 `179_986`，格数 1 |
| 升温融化（28_000 mdeg，雪深 500_000 mm） | `melted_mm = 24_000`，`melt_water = 2_399`，余雪 `476_000` mm |
| 融化对产流 | 同场景无水当量时下泄 `250` → 有雪水时 `850` |
| 雪保护（400 水 / 成本 50 → 可支付 8） | 无雪 `removed_mass = 8`；半强度增益 `32_767` → 保护系数 `32_768` → `4`；满增益 → 保护系数 `0` → 无体素记录 |
| 冻结开关关闭 | `delta`、`sediment_units`、水体/体素/生态与「完全没有雪层」逐位相同 |
| 一个回归年 24 tick（纬度 60_000，`IceConfig::new(-15_000, -5_000, 16_384, 32_768)`） | 融冰合计 `17_507`，冻结合计 `8_091`，每个 tick 的 `liquid + ice` 恒为 `10_000` |
| 冰对下泄 | `drain_coefficient(1_000, 1_000, 32_768) = 49_152`（75.0%），下泄 `250 → 187` |
| 冰对沉降 | `settle_ratio_with_ice(32_768, 32_767, 32_768) = 40_959`（1.25×） |
| 预算 | `requirement = { cells: 1, work: 1, entries: 1 }`，三个维度各「减一即拒」且状态逐位不变 |

## 7. 边界（本次未做）

- 雪密度是常量 `SNOW_DENSITY_Q16`，`SnowCell.density_q16` 只是给后续「密实化」预留的字段，本 tick 不演化；
- 冰只建模为水量相态，不改体积/高程，因此不影响 `analyze_d8` 的流向与河网提取；
- 雪 / 冰不进 `persist` 以外的外部格式，`codec` 只做 `VERSION` 3 的向后不兼容升版。
