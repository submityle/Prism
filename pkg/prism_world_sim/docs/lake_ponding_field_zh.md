# 洼地蓄水湖泊场（prism_world_sim 0.1.0）

本文记录在既有「气候 → 产流 → 侵蚀 → 输运 → 养分/生态」与「事件 → 河网」之上追加的第五层：

* **洼地识别与填平**（`pkg/prism_world_sim/src/lake.rs`：`spill_elevations`）：整数 priority-flood 求每格「溢出高程」，结果与遍历起点无关。
* **湖泊对象与水位账本**（同文件：`Lake` / `LakeSet` / `apply_ponding`）：把洼地聚成稳定 id 的湖，逐 tick 结清「入流 / 蒸发 / 溢出」三笔账，并把出流接回水文链路。

状态：SHIPPED（默认特性即生效；未配置 `WorldSimConfig::lake` 时逐位等于旧基线）。

不变量（全部由 `text/unit/lake.rs` 的可执行断言守住）：

1. **溢出高程不低于地形**：`spill(cell) >= elevation(cell)`，逐格断言；边界格（有水平邻格在域外）的溢出高程恒等于自身高程。
2. **起点无关**：`SpillOrder::Canonical` 与 `SpillOrder::Reversed` 两次填平得到**逐位相同**的 `SpillMap`（同一张 `BTreeMap`、同一批 key、逐 key 相同值），因此不允许任何「按插入顺序 / HashMap 迭代顺序」决定结果。
3. **水位有界**：湖水位只能落在 `bed <= level <= spill`；越界是显式错误 `LakeError::LevelOutOfRange { level, min, max }`，**不是 clamp**。
4. **低于 spill 零出流**：`level < spill` 时 `spill_out == 0` 且不写任何格子（`records` 为空）。
5. **逐 tick 闭合**：`storage_before + precipitation == storage_after + evaporation + spill_out`，`LakeSnapshot::is_closed()` 在 `apply_ponding` 内**每湖每 tick 校验一次**，不满足直接返回错误而不是产出坏账本。
6. **湖泊关闭即恒等**：`WorldSimConfig::lake == None` 时 `RouteCoupling.lake == None`，`route` 的 `available` 不做任何乘法，`SimulationDelta` 逐位等于未接本层。
7. **全整数、无随机、无时钟**：水量一律毫米（`u32` 每格存量，1 单位 = 1 mm × 1 格），容量/账本 `u64`，比例 `u16` 定点（分母 `65535`），乘法走 `u128` 再 floor。
8. **两遍逐位相同**：同一世界两遍运行 `TickReport`（含 `delta` / `lake` / `budget`）全字段相等。
9. **三项预算 fail-closed**：湖数 / 格点数 / work 任一减一即拒绝（`LakeBudgetExceeded`），`step` 回滚快照，状态逐位不变。

## 1. priority-flood：溢出高程

对每个格点求 **最小化「路径上最大高程」** 的逃逸代价（minimax path）：

```text
spill(cell) = min over paths P: cell → 域外   of   max elevation on P
```

实现是标准的 priority-flood（填平法），但全部在整数上跑：

* **种子**：所有「有水平邻格落在域外」的格子（边界格）以**自身高程**入堆。这是模型边界的定义：水从这里离开模型，不需要翻越任何地形。
* **前沿**：`BinaryHeap<Reverse<(i32, CellCoord)>>`，排序键是 `(溢出高程, 坐标)`。并列时按**规范坐标序**出堆，与入堆顺序无关。
* **松弛**：弹出 `(level, coord)` 后，对四个水平邻格 `n` 置 `spill(n) = max(elevation(n), level)`；若 `n` 已记录的溢出高程 `<= candidate` 则跳过（等价于 Dijkstra 的 settled 判定，因为堆按 `level` 单调出堆）。
* **无 HashMap 决定顺序**：地形与结果都是 `BTreeMap`，堆的并列键带坐标，`work` 只用于预算计数，不参与排序。

因此 `spill_elevations_in_order(.., Reversed, ..)` 只改变种子与松弛的**入堆顺序**，不改变任何数值；`priority_flood_is_independent_of_the_start_order` 对两种顺序断言 `SpillMap` 相等（`BTreeMap` 的 `PartialEq` 是逐 key 逐值比较）。

## 2. 湖泊对象：从洼地到湖

```text
wet(cell)      <=> spill(cell) > elevation(cell)
component      = wet 格点在 4 邻域下的连通分量（按规范坐标序枚举）
lake.spill     = max(spill(cell) for cell in component)
lake.bed       = min(elevation(cell) for cell in component)
lake.capacity  = Σ over cell in component of (spill - elevation(cell))
lake.outlet    = 分量外、与分量相邻的最低湿边界格
                （键 (elevation, coord)，故并列时按坐标定序）
lake.id        = FNV-1a(spill 的 4 字节 BE ‖ 逐格 (x, y, z) 的 4 字节 BE)
```

* **稳定 id**：只由「溢出高程 + 规范序的格点集合」派生，不含地址、时间、分配顺序。`lake_id_is_derived_from_the_basin_alone` 断言同一地形重建两次 id 相同，且 `lake_id(1000, [c])` 可独立复现。
* **`Lake` 是几何量**：`LakeSet::try_extract` 不写任何格子，也不读存量，所以提取出的 `Lake` 的 `storage` 为 0、`level` 停在 `bed`。`storage_at(level)` / `level_for_storage(storage)` 给出几何与水位之间的双射（分段线性、整数 floor），用于把「蓄水量」翻译成「水位」。
* **水位不是状态**：本层不引入持久化湖泊字段。湖的蓄水量**每 tick 从格点存量重算**（`Σ cell.water`，1 格 = 1 mm），水位 = `level_for_storage(蓄水量)`，超过 `capacity` 时饱和在 `spill`。这样 `SimulationDelta` 只需要逐格水位记录就能重放/逆放，不会出现「湖对象与格点存量不一致」的第二份真相。

## 3. 水位演进：三笔账

`apply_ponding(set, field, climate, flows, budget)` 对每个湖按固定顺序做三步，全部先在**格点存量的工作副本**上规划，预算准入后才写回字段：

1. **入流（降水）**：`millimetres = precipitation_mm / 1000`（`ClimateCell.precipitation_mm` 是毫毫米），逐格计入，受该格剩余容量 `capacity - water` 约束；只记实际记入的量。
2. **出流（蒸发）**：`evaporation = floor((storage_before + precipitation) * evaporation_ratio / 65535)`，从湖格按规范序扣，扣不满即错误（账本自身不一致）。
3. **出流（溢出）**：`overflow = (storage_before + precipitation - evaporation) - capacity`。只有 `overflow > 0` 才动出流口：`release = min(overflow, 出流口剩余容量)`，从湖格扣 `release`、给出流口加 `release`，剩下的水留在湖里（下一 tick 继续，可能因出流口满而滞留）。**低于 spill 时水位算出的 mid 一定 `<= capacity`，故 `overflow == 0`，出流恒为 0。**

闭合式就是这三步的记账结果：

```text
storage_before + precipitation == storage_after + evaporation + spill_out
```

`downflow`（本 tick 从上游下泄进湖的水量，`LakeSet::downflow_into` 按 `FlowDelta` 汇总）**已经包含在 `storage_before` 里**（route 先写字段），所以它只作为归因字段出现在快照中，不重复计入闭合式；这一点在 `LakeSnapshot` 的文档与测试里都写明。

## 4. 与既有链路的耦合点

| 位置 | 形式 | 恒等条件 |
| --- | --- | --- |
| `hydrology::RouteCoupling.lake` | `Option<&BTreeMap<CellCoord, u16>>`，在 disturbance 径流系数之后、`downhill` 计算之前对 `available` 做一次 `apply_coefficient` | 字段为 `None`，或该格不在任何湖里（查表 miss）→ 完全不乘 |
| `sim::WorldSimConfig.lake` | `Option<LakeConfig>`；`with_lake` 建造 | `None` |
| `sim::TickBudget.lake` | `LakeBudget { max_lakes, max_cells, max_work }`，`from_work_units` 由 work/output 推导 | 预算维度不影响结果 |
| `sim::SimulationDelta.lake_deltas` | 逐格 `(before_water, after_water)`，20 字节/条 | 无湖 → 空 |
| `codec` | `VERSION 5 → 6`，第九段计数 + 20 字节记录 | — |

* **乘性系数**：`coefficient = LakeConfig.discharge_ratio`，`NEUTRAL_COEFFICIENT = 65535` 时 `apply_coefficient(x, 65535) == x` 精确成立（`u64` 乘法后整除），所以「湖泊全放行」逐位等于不乘。
* **无同 tick 环**：湖泊只读当 tick 已定稿的气候采样与**上一 tick 末态的格点存量**（`try_extract` 只读高程），写回发生在 `route` 之后；生态读的是 `route` 之后的水量，故既有 1 tick 反馈延迟不变。
* **重放/逆放**：`apply_delta` 在流量校验之后、体素校验之前校验湖泊记录（坐标升序、唯一、不空转、`before_water` 必须等于「本 tick 起始存量 + 本 tick 已记流量净额」），`reverse_delta` 反向复原；两者都在写入前拒绝伪造记录。

## 5. 手工地形上的实测数字

固定地形 `pit`：3×3，中心 `(1,0,1)` 高程 0，八邻格高程 1000，容量 60000。

| 观测 | 数值 |
| --- | --- |
| `spill((1,0,1))` | 1000 |
| `bed` / `spill` / `capacity` / `area` | 0 / 1000 / 1000 / 1 |
| `outlet` / `outlet_elevation` | `(0,0,1)` / 1000（四个邻格同为 1000，按 `(elevation, coord)` 取 x 最小者） |
| `lake.requirement()` | `{ lakes: 1, cells: 9, work: 73 }`（9 格 × `SPILL_WORK_PER_CELL` 8 + 湖面 1 格） |
| 存量 400（低于 spill） | `records` 空、`spill_out 0`、`level 400` |
| 存量 1600（高出容量 600） | `spill_out 600`、湖剩 1000、出流口 600、`is_closed` 成立 |
| 降水 9 mm/tick + 蒸发 `256/65535` | 400 → `409 - 1 = 408` → 416 → 424 → 432 → 440（5 tick，逐 tick 闭合） |
| `route` 侧（源 1000 高程、存量 4000、目标 0 高程） | 基线 `amount = 1000`；系数 65535 → 1000（恒等）；系数 32768 → `available 1999 → ⌈1999/4⌉ = 500` |
| 预算（存量 1600 的 pit） | `usage = { lakes: 1, cells: 11, work: 75 }`（9 格走查 + 2 条写记录） |

## 6. 三项预算与 fail-closed

* `LakeBudget` 与 `RiverNetwork`/`Disturbance` 同构：`LakeBudgetDimension::{Lakes, Cells, Work}`、`LakeRequirement`、`admit()` 按**固定维度序**（Lakes → Cells → Work）逐项比较，超限返回 `LakeBudgetExceeded { dimension, required, limit }`。
* 两处准入：`spill_elevations` 在**填平之前**准入 `{ 0, cells, cells × 8 }`；`LakeSet::try_extract` 在**集合发布之前**准入真实湖数；`apply_ponding` 在**写回字段之前**准入写记录数（cells/work 各加 `records.len()`）。
* 实测减一（pit，存量 1600）：`max_lakes = 0` → `(Lakes, 1, 0)`；`max_cells = 8` → `(Cells, 9, 8)`；`max_work = 71` → `(Work, 72, 71)`。三种情形 `WorldSim` 均与拒绝前逐位相同。
* `step` 的回滚条件已加入 `config.lake.is_some()`，因此湖泊层的任何拒绝都会回到 tick 前快照。

## 7. 实测数字与验证命令

```text
cargo test -p prism_world_sim --offline                     123 passed（基线 107 + 16 新增）
cargo test -p prism_world_sim --features persist --offline  129 passed（基线 113 + 16 新增）
cargo fmt  -p prism_world_sim -- --check                    clean
```

`text/unit/lake.rs` 的 16 个测试覆盖：填平下界、单洼地几何、双起点逐位相同、水位有界（含越界报错）、低于 spill 零出流、溢出精确等于超容量部分、逐 tick 闭合、系数接线（恒等 / 半放行）、无洼地不产湖、湖泊关闭逐位等于旧基线、三项预算减一被拒、两遍逐位相同、codec 往返（含 v6 头部与非法记录拒绝）、delta 重放/逆放、伪造记录被拒、稳定 id。

## 8. 未覆盖的边界

* **垂直接缝**：填平与连通都只看 4 水平邻格（与 `analyze_d8` 的水平下泄一致），不跨 y 层连湖，也不做「上层湖淹没下层」。
* **出流口满则滞留**：出流口剩余容量不足时只放出去得下的部分，其余留在湖里且仍记在 `level == spill`，不报错也不额外排队。
* **蒸发的分配**：从湖格按规范序扣（先扣坐标小的），不是按水面面积比例分摊；湖面各格水位不同时，扣减顺序会影响哪一格先见底，但总量与闭合式不受影响。
* **湖不参与侵蚀/输运**：湖泊只改 `available` 与格点存量，不新增沉积/冲刷口径，故河道沉降比例对湖面格无效。
* **`Lake::level` 的语义**：几何对象不持水量，`level()` 恒为 `bed`；水位请读 `LakeSnapshot::level_before/level_after` 或 `level_for_storage`。这是刻意的单一真相选择，不是遗漏。

## 9. 多维质量评估（§12）

| 维度 | 评估 |
| --- | --- |
| **性能** | 填平是 `O(cells · log cells)`（堆），湖提取是 `O(cells log cells + Σ area log area)`，`apply_ponding` 是 `O(Σ area log area)`；每 tick 重算湖几何（不做增量），因此湖数上千时「每 tick 一次全量 priority-flood」是主要成本，可用 `LakeSet` 跨 tick 复用（填平只依赖高程）来摊薄——本轮为保持纯函数与逐位可重放**未**引入缓存，属刻意取舍。 |
| **效果** | 洼地不再凭空消水：低于 spill 蓄水、达到 spill 才出流，实测 1600 → 1000 + 600、降水 9 mm/tick 逐 tick 结清；旧基线在无洼地地形上逐位不变。 |
| **易用性** | 只需 `WorldSimConfig::with_lake(LakeConfig::new(discharge, evaporation))` 一行开启；`TickReport.lake` 直接给出每湖的水位/蓄量/降水/蒸发/溢出的可断言快照。 |
| **易维护性** | 湖账本集中在 `lake.rs` 一个纯函数（`apply_ponding`）+ 一个纯函数（`spill_elevations`），无跨模块可变状态；闭合式在产出点自检，坏了立刻报错而不是静默漂移。 |
| **易拓展性** | 预算维度、系数通道、记录格式都与既有 `RiverNetwork`/`Disturbance` 同构，新增第六段只需照抄三段式；`discharge_ratio`/`evaporation_ratio` 已可表态「全放行 / 全蒸发」。 |
| **易迭代性** | `codec` 每层一段、逐段计数，加段即升 `VERSION`；`NEUTRAL` 允许同一地形下 A/B 两遍只差配置，逐位可比。 |
| **健壮性** | 越界水位显式报错、闭合式不成立即报错、预算先准入后写、`step` 快照回滚；`i32` 高程差用 `try_from`，`u32` 存量加减全 `saturating`，`u128` 中间量避免乘法溢出。 |
| **安全** | `#![no_std]`、`#![forbid(unsafe_code)]` 保持；无浮点、无随机、无时钟、无 HashMap 迭代；生产代码无 `unwrap/expect/panic!`（`panic!` 只出现在测试的 `else` 分支）。 |
