# 扰动事件与次生演替（prism_world_sim 0.1.0）

- 状态：**SHIPPED**（同版本未发布里程碑；含破坏性 delta ABI 变更，见 §7）
- 适用引擎：Prism（Rust workspace，edition 2024，MSRV 1.96）
- 代码：`pkg/prism_world_sim/src/disturbance.rs`（新增）＋ `sim.rs` / `ecology.rs` / `hydrology.rs` / `codec.rs` / `persist.rs` / `lib.rs` 的接线
- 证据：`pkg/prism_world_sim/text/unit/disturbance.rs`（11 个测试，10 个默认 + 1 个 `persist`）

本文记录在既有「气候 → 植被 → 天气 → 河网 → 产流 → 侵蚀 → 输运 → 生态 → 种群 → 冰」之上追加的第九层：

* **扰动事件**（`disturbance.rs`）：火 / 风倒 / 虫害，一次性或按窗口清掉植被、并按强度改写土壤 fertility。
* **次生演替**：扰动后 cover 不瞬时回填，只能沿 `vegetation`/`ecology` 既有增长通道回升，速率被残留 fertility 与气候 suitability 共同约束。

## 1. 不变量（全部由可执行断言守住）

1. **无随机、无时钟**：事件是否活跃、scar 有多强，只由 `tick`、`cycle_ticks`、`start_tick_offset`、`duration`、`severity`、`scar_ticks` 决定。同一 tick 两遍采样逐位相同。
2. **空表即结构性空操作**：`DisturbanceConfig::empty()` 下 `DisturbanceCell::coefficients` 恒为 `DisturbanceCoefficients::NEUTRAL`（`suitability = growth_gate = 65535`、`runoff == WeatherRatio::ONE`），`WeatherRatio::apply` 在 `is_identity()` 时直接返回入参，因此 `SimulationDelta` 与未接本层逐位相同。
3. **乘性整数系数**：本层不改写任何既有层逻辑，只产出三个整数系数（suitability 系数、growth gate、`WeatherRatio` 径流比），由既有 `apply_coefficient` / `blend_coefficient` / `WeatherRatio::apply` 作用到既有整数流上。
4. **无同 tick 环**：采样只读 `(config, tick, 生态坐标集)`；scar 系数被同一 tick 的增长链读到；清场写回发生在生态阶段之后，因此不可能反馈进它所抑制的那次增长。
5. **清场单调**：`after_biomass <= before_biomass` 恒成立（`apply_coefficient(biomass, 65535 - share)`），fertility 走 `nutrient_after` 饱和式记账，编解码双向拒绝「变得更绿」的记录。
6. **三项预算 fail-closed**：Cells / Work / Entries 任一不足即拒绝，`step` 回滚到 tick 起点快照，状态逐位不变。
7. **双向可逆**：`SimulationDelta` 同时携带 `before_*` 与 `after_*`，`apply_delta` 与本层独立重放、`reverse_delta` 逐位复原；重放会独立采样本层并重算 `transition`，篡改任一字段即被拒绝。

## 2. 事件模型：相位窗口 + 线性衰减疤痕

```text
cycle_index = tick / cycle_ticks
offset      = tick % cycle_ticks
点火        <=> offset == start_tick_offset          （火 / 风倒：一次性清场）
活跃        <=> offset ∈ [start, start + duration)   （虫害：窗口内每 tick 削减 share）
age         = tick - (cycle_index_occurrence * cycle_ticks + start)
scar(age)   = severity * (scar_ticks + 1 - age) / (scar_ticks + 1)   当 age <= scar_ticks，否则 0
share(虫害) = max(severity / duration, 1)           （夹到 1..=65534）
```

* `DisturbanceSpec::new(kind, center, radius_cells, start_tick_offset, duration, severity)` 在 `const` 上下文校验：`radius_cells >= 0`、`duration >= 1`、`severity >= 1`、`start + duration` 不溢出；**虫害额外要求 `duration >= 2`**，否则「按 tick 削减」退化成一次性清场。
* `DisturbanceConfig::new(cycle_ticks, scar_ticks, events)` 校验 `cycle_ticks >= 1`、`scar_ticks < cycle_ticks`（疤痕必须在下一个周期开始前归零，否则同一格会叠出超过 `severity` 的乘数）、每个 spec 的窗口完整落在周期内。
* 影响范围：`covers(coord)` 用**水平切比雪夫距离** `max(|dx|, |dz|) <= radius_cells`，垂直方向不设限（与 `weather` 同口径）。
* 采样域 = 生态场坐标集（`self.ecology.coordinates(active_region)`），与增长链同域，不额外引入格点。
* `ignition`（点火）与 `active`（窗口）分开记录：火/风倒只在点火 tick 清场，之后只留疤痕；虫害在窗口内每 tick 取一份 share。否则「火烧一次」会变成「烧 32 tick」。

## 3. 三种 kind 的系数与养分

乘性系数由 `kind_coefficients(kind) -> (suitability_gain, growth_gain, runoff_gain)` 给出，疤痕按 `coefficient = 65535 - apply_coefficient(scar, gain)` 折减：

| kind | suitability 系数（age 0） | growth gate（age 0） | 径流比（age 0） | 养分 |
| --- | --- | --- | --- | --- |
| 火 `Fire` | `65535 → 0` | `65535 → 0` | `65535+32768 / 65535` = **1.5×** | 烧失 `burn_gain = 16384`、灰烬 `ash_gain = 4096` |
| 风倒 `Windthrow` | `65535 → 49151`（0.75×） | `65535 → 32767`（0.5×） | **1.25×** | 只给倒木 `deadwood_gain = 8192`，不动 fertility 本体 |
| 虫害 `Infestation` | `65535 → 32768`（0.5×） | `65535 → 16383`（0.25×） | **1.125×** | 无（虫害不改土壤） |

* 火：`burn = apply_coefficient(fertility, share_of(consumed/capacity, 16384))`，`ash = apply_coefficient(consumed, 4096)`，`fertility' = nutrient_after(fertility, burn, ash)`。烧失按「被清掉的生物量占比」缩放，所以轻烧（部分清场）只掉部分 fertility。
* 风倒：`deadwood = apply_coefficient(consumed, 8192)`，只加不减——风倒把碳留在原地，土壤不退化，这正是它和火的生态差别。
* 虫害：`fertility` 原样保留，只按 share 反复清 biomass，因此「不一次清零」是结构性的（`share = severity/duration`），不是靠参数凑出来的。

## 4. tick 顺序（`WorldSim::run_tick`）

```text
next_tick
→ climate(try_build)
→ vegetation(try_build)
→ population(plan)
→ weather(try_build)
→ river(try_extract)
→ snow(plan + admit)
→ disturbance(sample + admit)      ← 在任何字段写入之前，一次性纳入预算
→ route  （读 scar 径流比）
→ erode
→ transport
→ ecology（读 scar 的 suitability 系数与 growth gate）
→ disturbance(apply 清场)           ← 在生态之后，清场不会反馈进本 tick 的增长
→ population(apply)
→ ice
```

* 依赖图仍是 DAG：`disturbance.sample` 只依赖 `(config, tick, 生态坐标集)`；`route` 与 `ecology` 读它的产出；`disturbance.apply` 只读 `ecology` 末态与自己的采样。
* 反馈宽度：清场对增长的抑制通过**下个 tick 的 fertility 与 scar 衰减**体现，而不是同 tick 回灌——与 `climate`/`vegetation`「只读上一 tick 末态」的纪律一致。
* 引用实现注记：本层采样点选在 `budget.snow.admit` 之后、`self.tick = tick` 之前，因为「先纳入预算、再发布 tick、最后写字段」是既有 fail-closed 结构；采样本身不读任何本 tick 会写的状态。

## 5. 次生演替：火烧迹地 vs 对照地块（实测数字）

夹具：两格世界，`A = (0,0,0)` 被烧、`B = (10,0,0)` 对照（相距 10 格，非水平邻居，crowding 项不进比较）；`capacity = 8192`、初始 `biomass = 4096`（半覆盖）、`fertility = 65535`、水分取最优值（stress 项为 0）、满肥满水下增长潜力 `127/tick`；`cycle_ticks = 1000`、`scar_ticks = 32`、火在 tick 1 点火、`severity = 65535`、半径 0。

cover（`biomass*65535/capacity`）曲线，`tick:火烧迹地/对照`（`text/unit/disturbance.rs` 逐位断言）：

```text
 1:0/33783      5:7/37847      9:127/41911    13:479/45975   17:1151/50039
21:2255/54103  25:3903/58167  29:6191/62231  33:9223/65535  37:12807/65535
```

* 点火 tick 迹地 cover 为 **0**（生物量清零），对照首 tick 已是 `33783`（`4096 + 127`）。
* `scar_ticks = 32` 窗口内迹地**单调回升**（`0 → 7 → 127 → 479 → 1151 → 2255 → 3903 → 6191 → 9223`），且**每一 tick 都严格低于对照**；窗口结束（tick 33）时迹地 `9223`，对照已饱和 `65535`，差距仍约 **7.1×**。
* 窗口后迹地继续沿同一增长通道爬升（tick 37 = `12807`），因为 fertility 被烧到 `57600`、增长潜力只有对照的 `0.879×`，所以永远不会在本窗口内追平——这正是「次生演替」而非「瞬时恢复」。
* 守恒式：`biomass' = biomass - consumed`，`fertility' = nutrient_after(fertility, burn, ash) = 65535 - 8191 + 256 = 57600`（实测断言值）。

风倒（`severity = 65535`、`fertility = 30000`）：`biomass → 0`，`fertility = 30000 + 514 = 30514`（倒木养分，实测断言值）——清场但**土壤不退化**。

虫害（`duration = 4`、`severity = 65535` ⇒ 每 tick `share = 16383`）：

```text
 1:24663/33783   2:18599/34799   3:14063/35815   4:10671/36831   5:10863/37847
```

* 首 tick 只掉到 `24663`（**未清零**），窗口内严格单调下降，第 4 tick 后 cover 已低于对照的一半（`10671 < 16384`）。
* 窗口结束（tick 5）立刻转入恢复（`10671 → 10863`），说明「按窗口削减 + 之后走增长通道」是同一套机制。

径流（火烧迹地径流增大）：`SedimentConfig::new(0, 32768, 4, 1)` 把 retention 置 0，从而**只剩径流系数**一个变量；同一坡面同一水量（源格 `800`）下，`flow.amount` 从 **200** 抬到 **300**，恰好 `×3/2`（实测断言 `burn == control * 3 / 2`）。

## 6. 预算与失败语义

* 新维度 `DisturbanceBudget { max_cells, max_work, max_entries }`，`from_work_units(work, output)` 与既有子预算同构（`max_cells = min(work, output)`，`max_work = work * 2 + occurrences`，`max_entries = output`）。
* `DisturbanceRequirement { cells, work, entries }`：`work = cells * DISTURBANCE_WORK_PER_CELL(2) + 命中事件数 * DISTURBANCE_WORK_PER_OCCURRENCE(1)`，`entries = 实际产生清场记录的格数`。
* `admit` 按 Cells → Work → Entries 顺序返回**第一个**超限维度；`run_tick` 在采样后立即 `try_build(..., budget.disturbance)?`，随后对实际记录数再做一次 `ledger.can_take` 整体准入——任一失败即 `SimulationError::DisturbanceBudgetExceeded`，`step` 回滚快照（`text/unit/disturbance.rs::overrun_rolls_back_to_the_tick_start` 断言 tick 与 cell 都不变）。
* 记录落盘还受共享 `BudgetLedger` 限制：每条记录 `take(1, 1)`，取不到就 `continue`（本层不产出半条记录）。

## 7. codec：破坏性 ABI 变更

* `codec::VERSION` **4 → 5**：`SimulationDelta` 尾部新增第八个记录向量 `disturbance_deltas`，编码顺序在 `population_deltas` 之后。
* 记录定长 **26 字节**（`DISTURBANCE_ENTRY_BYTES`）：`coord`(12) + `kind`(u16, 索引) + `before_biomass`(u32) + `after_biomass`(u32) + `before_fertility`(u16) + `after_fertility`(u16)。
* 解码侧严格校验：长度必须整段匹配（`reader.count(26)` 结合剩余字节反算，多一个字节即 `TrailingBytes`）、`kind` 必须能解析（否则 `InvalidRecord`）、`before_biomass >= after_biomass` 必须成立（编码与解码双向拒绝「变得更绿」的记录）、总记录数并进 `max_records` 预算。
* **不保留旧 ABI**：v4 数据流不带第八个计数，v5 解码器会把它读成 0 条记录而把剩余字节判为 `TrailingBytes`；反过来 v4 解码器读 v5 流会因多出的计数错位。仓库当前无已发布持久化数据（`0.1.0` 未发布），因此按用户口径直接换代，不做兼容分支。
* `persist`：`simulation_delta_to_transaction` / `transaction_to_simulation_delta` 走同一套 `encode_delta`/`decode_delta`，`text/unit/disturbance.rs` 与 `src/persist.rs::sample_delta()` 都补上了扰动记录，`--features persist` 下往返覆盖。

## 8. 多维质量评估（`docs/CODE_RULES.md` §12）

| 维度 | 状态 | 依据 |
| --- | --- | --- |
| 性能 | 满足 | 单 tick 采样是 `O(格数 × 事件数)` 整数运算；无堆分配之外的热路径分配（`cells` 一次 `with_capacity`）；系数只在 `sample_cell` 内用 `u64` 乘除，热路径无 float、无 `unsafe`。 |
| 效果 | 满足 | §5 用曲线证明「烧过地块 N tick 内显著低于对照且单调回升」；三种 kind 的生态差异由系数表结构性给出，不是参数凑出来的。 |
| 易用性 | 部分 | 事件表是 `&'static [DisturbanceSpec]`（与 `weather` 同口径），需要调用方用 `const` 表；`DisturbanceConfig::new` 的 `const` 校验把错误提前到编译期，但「虫害必须 `duration >= 2`」这条隐含约束需要读文档。 |
| 易维护性 | 满足 | 系数集中在 `kind_coefficients` / `kind_nutrients` 两张纯函数表，新增 kind 只需加一行 kind、一行系数、一行养分与一条 `COUNT` 断言。 |
| 易拓展性 | 部分 | 现在是「半径 + 切比雪夫」footprint；面状/带状扰动（河岸带、坡面火线）需要新增 footprint 变体，目前不提供。 |
| 易迭代性 | 满足 | 全部行为由 `config` 决定，`empty()` 是结构性空操作，可整层开关而不改调用点；疤痕长度与周期解耦（`scar_ticks < cycle_ticks` 由构造器强制）。 |
| 健壮性 | 满足 | 三项预算 fail-closed + `step` 回滚；解码严格校验；重放独立重算并拒绝篡改记录；`transition` 只可能让 biomass 单调不增。 |
| 安全 | 满足 | `#![forbid(unsafe_code)]`，生产代码零 `unwrap/expect/panic!/todo!/println!`；所有乘除走 `u64`/`u128` 中间量 + 饱和，无整型回绕。 |

### 8.1 关键折衷

* **选「纯相位」而非「累积状态」**：状态机式的疤龄会引入可漂移的历史量，也让 `apply_delta` 无法只靠 delta 重算。代价是「同一格连续两个周期被烧」时只会看到最近的疤痕（`max` 取强），不叠加。这对 `0.1.0` 可接受：叠加需要「疤痕队列」，会破坏 `SimulationDelta` 的定长记录，收益是极端参数下的细节保真。
* **选「清场写在增长之后」而非之前**：写在之前会让本 tick 的清场立刻压低同一 tick 的 cover 读数，看起来更「即时」，但会把同 tick 反馈引回增长链（`cover → gate → 增长`），违反既有「不立即回灌」纪律。代价是点火 tick 的 cover 读数要等下一 tick 才看到景观级效果——但 `TickReport.delta.disturbance_deltas` 已经精确记录了清场本身。
* **选「不做 ABI 兼容」**：见 §7，换取解码器没有历史分支。

### 8.2 已知未覆盖 / 后续

* 疤痕**不叠加**（见 8.1），同一格短周期内连续两次火烧只保留较强的一次。
* footprint 只有「圆形半径 + 切比雪夫」，没有风向拉伸、没有坡面火线、没有河岸带。
* 事件与**种群**没有直接耦合：火不直接杀死种群，只通过 cover 间接影响（`population` 读上一 tick 的 `vegetation` cover）。直接致死需要种群层给出「按 cover 比例削减」的入口，属后续里程碑。
* 事件与**雪/冰**无耦合（烧过的地块反照率变化未建模）。
* `DisturbanceConfig::empty()` 之外没有「按 kind 单独关闭」的开关；需要时用空 `events` 子表表达。
