# 天气事件层与河网提取（prism_world_sim 0.1.0）

本文记录在既有「气候 → 产流 → 侵蚀 → 输运 → 养分/生态」之上追加的两层：

* **事件层**（`pkg/prism_world_sim/src/weather.rs`）：暴雨 / 干旱 / 寒潮，由 tick 相位确定性驱动，以**乘性整数系数**接入降水、径流、侵蚀。
* **河网提取**（`pkg/prism_world_sim/src/river_network.rs`）：在 D8 累加之上提取河道链与汇流点，显式表达汇流拓扑，并把「河道内沉降比例不同」接进输运阶段。

不变量（全部由 `text/unit/weather_river.rs` 的可执行断言守住）：

1. **无随机、无时钟**：事件是否活跃只由 `tick`、`cycle_ticks`、`start_tick_offset`、`duration` 决定；同一 tick 两遍采样逐位相同。
2. **事件为空即恒等**：`WeatherRatio::apply` 在 `is_identity()` 时**直接返回原值**（不做除法），因此空事件层下 `SimulationDelta` 与 `SedimentTransport` 与未接事件层逐位相同。
3. **乘性整数系数**：事件只读气候系数，产出 `(降水, 径流, 侵蚀)` 三个 `WeatherRatio`，由 `apply` 以 `u128` 乘法 + floor 除法作用到既有整数流上。
4. **无同 tick 环**：事件层只依赖 `(config, tick, climate)`；河网只依赖**上一 tick 末态**的 `HydrologyField` 高程，在 `route`/`erode` 之前构建。
5. **守恒不破**：含事件与河网时 `eroded == deposited + exported` 逐位成立（河道只改沉降比例，不搬动质量）。
6. **顺序无关 + 两遍逐位相同**：cell 表正序 / 逆序建场得到相同 `RiverNetwork`；同一 schedule 两遍运行 `TickReport` 全字段相等。
7. **四项预算 fail-closed**：事件数 / 河段数 / 汇流点数 / 累加 work 任一减一即拒绝，`step` 回滚快照，状态逐位不变。

## 1. 事件模型：相位驱动的窗口

```text
cycle_index = tick / cycle_ticks
offset      = tick % cycle_ticks
事件活跃    <=> offset ∈ [start_tick_offset, start_tick_offset + duration)
```

* 每个 `WeatherEventSpec` 一次性写死 `kind / center / radius_cells / start_tick_offset / duration / intensity`，`WeatherConfig::new(cycle_ticks, &'static [spec])` 在 `const` 上下文校验「窗口完整落在周期内」且 `duration >= 1`、`intensity >= 1`。
* 活跃事件被展开成 `WeatherEvent { start_tick, end_tick }`，`is_active_at(t)` 为**半开区间** `[start_tick, end_tick)`；`start_tick = cycle_index * cycle_ticks + start_tick_offset`，所以「同一事件在每个周期重复出现，起止 tick 随周期平移」，没有累积漂移。
* 影响半径：`covers(coord)` 用**水平切比雪夫距离** `max(|dx|, |dz|) <= radius_cells`（垂直方向不设限，事件作用在同一列的所有格子上）。
* 采样域 = 气候场的格点集合（`WeatherField::build(config, tick, &ClimateField)` 遍历 `climate.cells()`），因此事件层与气候层同域、不额外引入格点。

## 2. 乘性系数：三种事件 × 三个通道

`intensity = i ∈ 1..=65535`，定点分母 `RATIO_SCALE = 65_535`：

| 通道 | 暴雨 Storm | 干旱 Drought | 寒潮 ColdSnap |
| --- | --- | --- | --- |
| 降水 `precipitation` | `(65535+i)/65535` | `(65535-i)/65535` | `1`（雪照落照计） |
| 径流 `runoff` | `(65535+i)/65535` | `(65535-i)/65535` | `(65535-i)/65535` |
| 侵蚀 `erosion` | `(65535+i)/65535` | `(65535-i)/65535` | `(65535-i)/65535` |

* `i = 65535` 是各类型的极端：暴雨直接翻倍，干旱 / 寒潮压到 0。
* **同类型取最大强度**后按 `kind` 顺序（Storm → Drought → ColdSnap）用 `WeatherRatio::compose` 连乘，因此同一格被多事件覆盖时结果与事件书写顺序无关。
* `WeatherCell.precipitation_mm = precipitation.apply(climate.precipitation_mm)`，即「事件后的降水量」是一个派生整数，不反写气候场。

`WeatherRatio::apply`：

```text
apply(value) = value                        if numerator == denominator   // 恒等短路
             = floor(value * numerator / denominator)   // u128 中间量，越界饱和到 u32::MAX
```

恒等短路是「空事件层逐位等于旧基线」的**结构性**保证，而不是靠 `x*65535/65535 == x` 这种数值巧合。

## 3. 耦合点：三个乘性接入位置

| 阶段 | 位置 | 作用 |
| --- | --- | --- |
| 产流 | `HydrologyField::route` → `RouteCoupling { weather, .. }` | 在气候 `runoff` 系数之后，对 `available` 再乘一次 `weather.runoff_at(src)` |
| 侵蚀 | `WorldSim::erode` → `ErosionRates { weather, .. }` | 对 `removable = apply_coefficient(payable, erodibility)` 再乘 `weather.erosion_at(coord)`，随后夹紧到 `payable = water / water_cost`（见 §8） |
| 输运 | `plan_transport_with_channel(..., ChannelSettle { cells, settle_ratio })` | 沉降目的地在河道内时用 `RiverConfig::channel_settle_ratio` 取代 `SedimentConfig::settle_ratio`；`max_hops` 到顶的就地沉降分支不变 |
| 重放 / 逆放 | `apply_delta` / `reverse_delta` | 用同一组事件场与河网重算 flow / erosion / nutrient，保证 replay 与正演逐位一致 |

顺序不变：`climate → vegetation → weather → river → route → erode → transport → ecology`，其中 `weather` 只读 `climate`，`river` 只读 `hydrology` 的**上一 tick 末态**高程，因此 tick 内依赖图仍是 DAG（生态 cover 仍延迟 1 tick）。

## 4. 河网提取：D8 累加 → 阈值 → 河段 / 汇流点

已有 `HydrologyField::analyze_d8`（8 邻域 D8、严格更低才选、同高按 `(elevation, coord)` 最小打破并列、`accumulation` 含自身）**被复用而不是重写**；`RiverNetwork::try_extract` 只在其上加拓扑层：

1. 只保留**两端都是河道单元**的边（`accumulation >= threshold`），得到 `channel_edges: BTreeMap<CellCoord, CellCoord>`。
2. 按 `(elevation 降序, coord 升序)` 遍历河道单元——这个顺序保证「下游一定后于上游」，天然是拓扑序。
3. 分解规则：单元 `c` 的**入度 == 1** 且其唯一上游已有河段 ⇒ 续接该河段（追加到 `cells` 尾部、`mouth = c`）；否则开新河段（`head = mouth = c`）。于是河段在**出口**或**汇流点上一格**结束，汇流点本身总是新河段的源头。
4. 汇流点 = 入度 ≥ 2 的单元，记录 `inflows`（汇入河段 id，升序）与 `outflow`（从该点继续的河段 id）。

拓扑表达：

| 类型 | 字段 | 语义 |
| --- | --- | --- |
| `RiverReach` | `head` / `mouth` | 河段首 / 末单元 |
| | `cells` | 上游 → 下游顺序的单元序列，`cells[0] == head`、`cells.last() == mouth` |
| | `accumulation` | `mouth` 处的累加量 |
| | `upstream_accumulation` | `head` 处的累加量 |
| | `upstream: Vec<usize>` | 汇入 `head` 的河段 id（升序），源头段为空 |
| | `downstream: Option<usize>` | `mouth` 之后继续的河段 id |
| `RiverConfluence` | `coord` / `accumulation` | 汇流单元与其累加量 |
| | `inflows` / `outflow` | 汇入河段 id（≥2，升序）/ 流出河段 id |
| `RiverNetwork` | `cells` / `channel_edges` / `accumulation` | 河道单元集、河道边、逐格累加量 |

河段 id 按「源头被拓扑序首次访问的先后」编号，只依赖高程与坐标，因此**输入顺序无关**（有断言：正序 / 逆序建场得到相等的 `RiverNetwork`）。

## 5. 手工地形上的拓扑断言

`fork_field()` 六格梯地（两段独立河道在汇流点相会）：

```text
        a(30) -> b(20) -> c(10)..
                                :
        e(25) -> f(15) ......=> j(1)
```

`threshold = 1`（六格全是河道）时：

| 河段 | head | mouth | cells | accumulation | upstream_accumulation | upstream | downstream |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | a | c | a→b→c | 3 | 1 | — | 2 |
| 1 | e | f | e→f | 2 | 1 | — | 2 |
| 2 | j | j | j | 6 | 6 | 0,1 | — |

汇流点唯一：`{ coord: j, inflows: [0, 1], outflow: 2, accumulation: 6 }`。
`threshold = 3` 时只剩 `c`（3）与 `j`（6）两格：一条河段 `c→j`、零汇流点、`upstream_accumulation = 3`。

> 地形刻意把两条支流拉开两格：D8 走**八邻域**，若支流源头与汇流点成对角相邻，自己就会被捷径跨过整条链，fixture 便失去意义。

## 6. 与朴素累加暴力解逐项相同

`naive_accumulation` 在测试里**独立重写**了一份参考实现（自建 `D8_STEPS` 八方向表、严格更低、`(elevation, coord)` 最小并列规则、按起点逐格下行 +1），在 5×5 单峰地形上：

* `network.accumulation_at(coord) == naive[coord]` 对全部 25 格成立（峰顶 = 25）；
* 河道单元集合恰为 `{ coord | naive[coord] >= threshold }`；
* 每条河段的相邻单元都由 `downstream_of` 相连，`cells.len()` 求和等于河道单元数；
* 每个汇流点的 `inflows.len() >= 2`，且其 `outflow` 河段的源头正是汇流点本身。

## 7. 四项预算与 fail-closed

| 维度 | 需求推导 | 拒绝错误 |
| --- | --- | --- |
| `Events` | 本 tick 活跃事件数 | `WatershedBudgetExceeded { dimension: Events, .. }` |
| `Segments` | 提取出的河段数 | 同上（`Segments`） |
| `Confluences` | 提取出的汇流点数 | 同上（`Confluences`） |
| `AccumulationWork` | 被分析单元数 × `ACCUMULATION_WORK_PER_CELL(= 9)` | 同上（`AccumulationWork`） |

* `WatershedBudget::admit` 按 `Events → Segments → Confluences → AccumulationWork` 的固定顺序检查，返回**第一个**越界维度，因此错误内容与调用顺序无关。
* 事件层在**采样前**准入（活跃事件数已知），河网在**累加前**先按单元数准入、**返回前**再按河段 / 汇流点 / work 准入；任何拒绝都不产生部分状态。
* `WorldSim::step` 在 `config.weather.is_some() || config.river.is_some()` 时先克隆快照，任何 `SimulationError` 都整体回滚——测试逐项断言「减一的预算被拒绝且 `sim` 与快照相等」，并额外断言「刚好等于需求」被接受。
* `TickBudget::with_watershed_budget` 与 `WatershedBudget::from_work_units(work_units, output_records)` 保持既有 `TickBudget::new(work, output, dirty)` 签名不变（旧调用自动获得与该 work 预算成比例的上限）。
* `BudgetUsage.watershed` 与 `TickReport.weather` / `TickReport.river` 暴露本 tick 实际消耗与产物。

## 8. 实测数字

`weather_world` = 四格梯地 `130 > 100 > 60 > 20`、首格水 48、`water_cost_per_mass = 8`、`max_erosion_mass = 16`、
`retention_ratio = 0`、气候 `ClimateConfig::new(60_000, 1_000, 100, -35)`，gains 为 `(65_535, 60_000, 65_535)`。
`sea_level_y = -35` 把首格抬到 3 500 m，实测 `temperature = 5 250 mdeg`、`erodibility = 52 710`；
**这个「不是满值」的 erodibility 是刻意的**——只有 `erodibility < 65 535` 时 `removable < payable`，
侵蚀系数才有不被「可支付上限」吃掉的表现空间。

| 场景 | 产流总量 | 侵蚀量 | 沉积 | 出口 |
| --- | --- | --- | --- | --- |
| 基线（无事件） | 5 | 4 | 1 | 3 |
| 暴雨 `i = 32_767`（系数 3/2，tick 1 活跃） | 7 | 5 | — | — |
| 干旱 `i = 32_767`（系数 1/2，tick 1 活跃） | 3 | 2 | — | — |
| 暴雨 + 河道 `channel_settle_ratio = 0`（不滞留） | 7 | 5 | 0 | 5 |
| 暴雨 + 河道 `channel_settle_ratio = 65_535`（全滞留） | 7 | 5 | 5 | 0 |

* **侵蚀先夹紧到「可支付水量」再取整**：`payable = water / water_cost`，
  `removable = min(event.apply(apply_coefficient(payable, erodibility)), payable)`。
  暴雨想把 `4 * 3 / 2 = 6` 拉出来，但该格路由后只剩 `41` 水、`payable = 5`，所以实测是 `4 → 5`（1.25×）；
  干旱是缩小方向、不触顶，`4 → 2`（0.5×）就是系数本身。
  这条夹紧是**必须**的：正演对水做 `saturating_sub`，若不夹紧，`VoxelDelta` 会声明 `removed * 8 = 48` 的水量而格子只有 `41`，
  重放侧的 `ErosionWaterUnderflow` 会拒绝该 delta（本次正是由「重放/逆放」用例先发现的）。
* 产流总量因 `min(quarter, slope_limit, free_space)` 的三重取整而一般不成严格整数倍：本例 `5 → 7`（1.4×）。
* 三组河网场景都满足 `eroded == deposited + exported`（`5 == 1 + 4`、`5 == 0 + 5`、`5 == 5 + 0`），
  且「全滞留」与「不滞留」把出口 / 沉积分别压到 0，证明河道比例确实作用在输运的沉降分支上。
* 事件结束后回到基线：同一 schedule 在 tick 2 采样得到**空事件表**，其 `cells()` 与
  `WeatherField::build(WeatherConfig::empty(), ..)` 完全相等，`total_precipitation_mm()` 等于气候场总降水。
* 重放 / 逆放：把三个 tick 的 `SimulationDelta` 依次喂给同构世界并逆序回退，终态与初态逐位相等
  （用例 `weather_and_river_ticks_replay_and_reverse_exactly`）。

## 9. 未覆盖的边界

* 事件只作用于**同一水平列**的全部格子（切比雪夫半径，垂直不设限）；不支持按海拔分层的雪线/逆温。
* 河网只沿 D8 单流向，不支持多流向（MFD）分摊，也不做湖泊 / 洼地填充（与既有 `analyze_d8` 一致：无更低邻格即 sink）。
* 寒潮只压径流与侵蚀，不引入冻土状态位（无跨 tick 记忆项）。
* 河网不写进 `SimulationDelta`：它是 `delta.tick` 与上一 tick 末态高程的派生量，重放 / 逆放时用同一纯函数重建（`codec` 的 `VERSION` 仍为 2）。
