# 种群动力学与迁徙（prism_world_sim 0.1.0）

适用引擎：Prism workspace（`prism_world_sim` 0.1.0-dev）。状态：**SHIPPED**。

本文记录在既有「气候 → 植被 → 天气 → 河网 → 侵蚀 → 输运 → 生态」之上追加的一层：

* **种群层**（`pkg/prism_world_sim/src/population.rs`）：3 个固定物种（草食 `Grazer` / 肉食 `Hunter` / 杂食 `Omnivore`），每格每物种一个 `u32` 存量，承载力由**植被覆盖率 × 气候适宜度**给出，捕食关系由**固定关系表**耦合。
* **迁徙**：同一 tick 内按「本格压力 + 邻格剩余空位」在 4 邻域之间搬人，整数配额分摊、余数按固定平局规则分配、总量逐位守恒。

不变量（全部由 `text/unit/population.rs` 的 11 个可执行断言守住）：

1. **无浮点**：从承载力到捕食到迁徙，全部是整数乘除，取整方向在 §2 逐条写死。
2. **无随机、无时钟**：只依赖 `(config, tick, 域, 气候场, 植被场)`；同一 tick 两遍采样逐位相同。
3. **单 tick 闭合**：每条 `PopulationDelta` 满足
   `before + born + intake + immigrated == after + died + eaten + emigrated`（`is_closed()`，`u64` 域内求值）。
4. **捕食不超过猎物**：`eaten <= 猎物当 tick 可用量`，且 `intake <= eaten`。
5. **迁徙总量守恒**：全部记录上 `Σ emigrated == Σ immigrated`（逐物种）。
6. **禁用即恒等**：`PopulationConfig::disabled()` 在 `plan` 开头短路返回「存量原样、零记录、零预算」，因此「配置了该层但全关」与「完全不配置该层」逐位相同。
7. **四项预算 fail-closed**：species / cells / work / entries 任一减一即拒绝，`WorldSim::step` 回滚到 tick 前快照、状态逐位不变。
8. **反馈延迟一 tick**：种群读**当 tick** 的植被/气候（它们已在本 tick 早段定稿）、读**上一 tick 末态**的自身存量；生态与水文完全不读种群，故 tick 内依赖图仍是 DAG。

## 1. 数据模型

```text
Species        = { Grazer, Hunter, Omnivore }        // index() 即存量数组下标
PopulationCell = { coord, stocks: [u32; SPECIES_COUNT] }
PopulationDelta= { coord, species, before, after,
                   born, died, eaten, intake, emigrated, immigrated }
```

* `POPULATION_CEILING = 65_535`：单格单物种存量上限（与 `NEUTRAL_COEFFICIENT` 同宽，保证任何系数乘回去都不溢出 `u32`）。
* `PopulationField` 的格表按 `CellCoord` 的 `Ord` 升序存放（`set_stock` 二分插入），因此编码、遍历、报告都不依赖插入顺序。
* 域的规范化：`normalized_domain` 对传入域 `sort_unstable` + `dedup`，同一格点重复出现只算一次（预算也按去重后的数量记）。

## 2. 方程（全部整数，取整方向逐条标注）

记号：`N` = 该格该物种的 tick 起始存量，`K` = 承载力，`C = 65_535`（`NEUTRAL_COEFFICIENT`），`⌈x⌉` 为向上取整、`⌊x⌋` 为向下取整（整数除法的默认方向）。

### 2.1 生境与承载力

```text
habitat        = ⌊cover * suitability / C⌋                      // 向下取整
K(Grazer)      = min( ⌊habitat * 65535 / C⌋, 65535 ) = habitat
K(Omnivore)    = min( ⌊habitat * 24576 / C⌋, 65535 )
K(Hunter)      = min( ⌊prey * 6553 / C⌋, 65535 )   // prey = 本格草食的起始存量
```

* `cover` 取自 `VegetationField::cover_at(coord)`（该层缺失或坐标不在场内 → `0`，于是 `K = 0`，正对应「无植被 → 衰减到 0」）。
* `suitability` 取自 `ClimateField::coefficients(coord).suitability`（缺失 → `C`，即不额外打折）。
* 肉食的承载力**只**取决于猎物的当前存量，不直接看植被：捕食者的「资源」是猎物，自洽且避免第二套植被折算系数。
* `HUNTER_PREY_MIX = 6_553 ≈ C/10`：一格草食满载时最多养 `6_553` 只肉食。

### 2.2 逻辑增长（受季节调制）

```text
room     = max(K - N, 0)
raw      = ⌈ N * room * growth / (K * C) ⌉        // growth 为 [0, C] 定点系数
born     = min( room, ⌈ raw * season_share / C⌉ )
```

* 两项都**向上取整**：`N = 1`、`0 < raw < 1` 时仍会生 1 个，否则「1 只永远长不起来」会卡在不动点。向上取整的代价是「每 tick 至少 +1」，但 `min(room, …)` 保证**绝不越过 K**。
* `room == 0 || N == 0 || growth == 0 || season_share == 0` → `born = 0`（分母为零的分支提前返回，不做除法）。
* `season_share = SEASON_BIRTH_SHARE[season.index()]`，按 `Season::index()`（0=夏、1=秋、2=冬、3=春）取
  `[65_535, 49_152, 32_768, 57_344]`，即夏 100%、秋 75%、冬 50%、春 87.5%。气候层缺失时取夏值（`SEASON_BIRTH_SHARE[0]`），等价于「没有季节调制」。
* `growth = 0`（`PopulationConfig::disabled()` 的一部分）时 `born ≡ 0`，这是「禁用即恒等」在增长项上的落点。

### 2.3 自然死亡

```text
died_natural = min( N, ⌈ N * death / C⌉ )
```

向上取整的理由与出生对称：`death > 0` 时小存量也**必然**衰减，不会因 `⌊N*death/C⌋ = 0` 而卡住不死（`N = 1, death = 16_384` → `died = 1`）。`death = 0` 是合法的「无自然死亡」世界，用于精确验证「丰饶时长到 K 就停住」。

### 2.4 拥挤/饥饿调和

```text
excess = max(available - K, 0)
died   = died_natural + ⌈ excess / 2 ⌉
```

* 生境塌缩（例如植被被剥光）时**不是瞬杀**：每 tick 只饿死超出量的一半，存量单调下降并在有限 tick 内精确收敛到 0（`⌈excess/2⌉ >= 1` 保证只要还有超出就继续掉）。
* 只死「超出整个 K」的部分而不死「超出增长容许量」的部分，因此 `N < K` 时这一项恒为 0，不会与增长项互相抵消。

### 2.5 捕食耦合（固定关系表 + 显式顺序）

```text
PREDATION = [ (Hunter, Grazer, 32_768), (Omnivore, Grazer, 16_384) ]   // 顺序即施加顺序

appetite = ⌊ predator_available * hunt_gain / C⌋
eaten    = min( appetite, prey_available )
intake   = min( eaten, ⌊ eaten * efficiency / C⌋ )
```

* `predator_available` / `prey_available` 是**本 tick 已完成出生与死亡之后**的存量（`Work::available() == settled()`），所以捕食吃的是「本 tick 活着的个体」。
* `eaten` 的**向下取整**：捕食是「食欲」的一部分，宁可少吃不多吃；`min(…, prey_available)` 是不变量 4 的落点。
* `intake` 的向下取整 + `min(eaten, …)`：`efficiency < C` 时捕食者永远吃不满（能量耗散），且绝不凭空多出个体。
* 关系表顺序固定（先 Hunter 再 Omnivore），肉食吃剩下的才是杂食的口粮——这是本层**唯一的顺序依赖**，写死在常量里，与遍历顺序无关。
* `hunt_gain = 0`（默认 `PopulationConfig::new` 的取值）→ `eaten = 0`，捕食项消失，剩余解法退化为「独立的单物种逻辑增长 + 迁徙」。

### 2.6 单 tick 账面（闭合式）

```text
settled = before + born + intake - died - eaten          // 饱和运算，迁移前
mobile  = settled - emigrated                            // 可迁出量
after   = settled + immigrated - emigrated               // 记录与状态的最终存量
```

展开即不变量 3：

```text
before + born + intake + immigrated == after + died + eaten + emigrated
```

`after` 同时写进 `PopulationDelta.after` 与 `PopulationCell.stocks[species]`，两者由同一个 `Work` 算出，不存在两份账。

## 3. 迁徙

### 3.1 压力与配额

```text
pressure = C - habitat                       // 生境越贫瘠，越倾向迁出
base     = ⌊ stock * migration / C⌋           // migration 为 [0, C] 定点系数
quota    = min( stock, ⌊ base * pressure / C⌋ )
```

* `stock` 取 `mobile`（已扣本格迁出），`pressure = 0`（生境满载 `habitat == C`）时 `quota = 0`：生境满分不走人。
* 两级**向下取整**，`min(stock, …)` 保证不迁出超过持有量。

### 3.2 配额分摊与余数平局

对每个源格、每个物种：

```text
neighbours = coord.horizontal_neighbors()             // 固定顺序 [(x-1), (x+1), (z-1), (z+1)]
free[j]    = max(K_j - settled_j, 0)                  // 邻格剩余空位（迁移前的 settled）
total      = Σ free[j]                                // 只统计在域内的邻格
share[j]   = min( free[j], ⌊ quota * free[j] / total⌋ )   // 向下取整
given      = Σ share[j]
remainder  = quota - given
for j in 0..4:  while remainder > 0 && share[j] < free[j]:  share[j] += 1; remainder -= 1
```

* **余数按固定邻居顺序逐个补**（先 `-x`、再 `+x`、再 `-z`、再 `+z`），所以平局结果与任何遍历顺序无关；测试 `migration_remainder_follows_the_fixed_neighbour_order` 用「三格同生境、中间格迁出」把这条写死：`quota = 9` → `-x` 得 5、`+x` 得 4。
* 每笔分配**同时**记两个方向：`source.emigrated += moved` 与 `target.immigrated += moved`，随后 `free[target] -= moved`、`free[source] += moved`（腾出的空位可被后续源格使用）。因此

```text
Σ emigrated == Σ immigrated            // 逐物种，逐 tick
```

* 同 tick 内**只能搬一次**：`quota` 读 `mobile = settled - emigrated`，且迁入不写回 `settled`（写在 `immigrated`），所以「刚迁进来的个体」不会在同一 tick 再被搬走，避免同 tick 环。

## 4. 预算与失败

```text
PopulationRequirement { species = 3, cells = 域格数, work = cells * 9, entries = cells * 3 }
PopulationBudget      { max_species, max_cells, max_work, max_entries }
```

* 准入顺序：`Species → Cells → Work → Entries`，**在规划之前**整体判断（`budget.admit(...)`），越界返回 `PopulationBudgetExceeded { dimension, required, limit }`，此时一个字段都没写。
* `POPULATION_WORK_PER_CELL = 9` 的构成：`3` 次出生/死亡账（按物种）+ `2` 次捕食关系 × 每格一次 + `1` 次拥挤调和 + `3` 次迁徙配额（按物种）。
* `POPULATION_ENTRY_BYTES = 46`（coord 12 + species 2 + 8×u32），`entries = cells * 3` 与 `SimulationDelta.population_deltas` 的条数一一对应。
* `TickBudget::new(work_units, output_records, dirty)` 继续按既有口径派生：`PopulationBudget::from_work_units` 取 `max_cells = min(work_units, output_records / 3)`。
* `WorldSim::step` 在 tick 有任一可选层配置时先克隆快照，`run_tick` 返回 `Err(SimulationError::PopulationBudgetExceeded { .. })` 时整体回滚，重试用更大预算看到的是同一状态（测试 `a_rejected_population_budget_writes_nothing` 逐维度减一验证）。

## 5. 确定性

* 只有整数乘除、`min`/`max`、以及饱和加减；没有浮点、没有哈希遍历、没有随机源。
* 域经 `sort_unstable` + `dedup` 规范化；格表按 `coord` 有序；邻居顺序是常量数组；捕食顺序是常量表。
* 同一 tick 序列两遍运行：`TickReport` 全字段相等（测试 `frozen_climate_repeats_the_population_sequence_bit_for_bit` 在冻结相位下跑 6 个 tick，逐条比较 `population_deltas` 与 `population.cells()`）。
* `PopulationField` 的 `tick` 字段只在相位真正应用时被 `set_tick` 推进（`population_phase_runs()` 为真），未配置该层的世界不会被推进。

## 6. 持久化

* `SimulationDelta` 尾部新增第 7 段 `population_deltas`，`codec` 的 `VERSION` 由 `3` 升到 `4`。
* 记录布局：`coord`(12) + `species`(u16, 2) + `before/after/born/died/eaten/intake/emigrated/immigrated`(8 × u32, 32) = **46 字节**。
* 编码与解码**双向**校验：`species` 必须能被 `Species::from_index` 解析、`is_closed()` 必须成立、`after <= POPULATION_CEILING`，否则 `CodecError::InvalidRecord`。
* 破坏性：`VERSION 3` 的旧档案（含「不保留旧 abi」口径下的任何旧快照）一律报 `UnsupportedVersion`，不提供迁移。理由：本 crate 明确不保留旧 abi，且加字段后旧字节流无法与解码器自洽。

## 7. 实测数字

| 场景 | 结果 |
|---|---|
| 冻结气候、单格、`growth = C`、`death = 0`、`N = 1` | 逐 tick 单调不减、始终 `<= K`，有限 tick 内**恰好**停在 `K` |
| 生境被剥离（`cover = 0` → `K = 0`） | 存量逐 tick 下降，最终精确为 `0`（记录全闭合） |
| 迁徙平局（三格同生境、中格迁出） | `quota = 9` → `-x`: 5、`+x`: 4，`Σimmigrated == 9 == Σemigrated` |
| 捕食（中格 40 草食 + 30 肉食、`hunt_gain = C`） | `eaten > 0`、`0 < intake <= eaten`，所有记录 `is_closed()` |
| 禁用层 vs 不配置层 | 3 格 × 25 = 75 只全部保留，`born/died/net_migration` 全 0，`budget.population == ZERO`，两份 `TickReport.delta` 相等 |
| 预算逐维度减一 | 4 个维度各自被拒，`step` 后状态与 tick 前逐位相同 |
| codec 往返 | 7 段完整 `SimulationDelta` 编解码逐位相等；开放记录（`born=1, died=2` 而 `after == before`）被拒 |

测试入口：`pkg/prism_world_sim/text/unit/population.rs`（11 个用例，经 `src/lib.rs` 的
`#[cfg(test)] #[path = "../text/unit/population.rs"] mod population_evidence;` 挂载）。

## 8. 多维质量评估

| 维度 | 结论 |
|---|---|
| 性能 | 每格每物种常数次整数运算；`plan` 只分配 `3 × cells` 个 `Work` 与 `3 × cells` 条记录，无排序（域已去重）；`migrate` 的 `BTreeMap` 只建一次，查询 `O(log n)`。 |
| 效果 | 逻辑增长 + 捕食 + 迁移构成完整闭环：植被给 K、捕食者在 K 内二次限制、迁移抹平空间梯度；季节调制让出生率随四季起伏（冬 50%、夏 100%）。 |
| 易用性 | `PopulationConfig::new(growth, death)` + `with_migration` / `with_hunt_gain`，全部 `const fn`，可在 `const` 上下文构造；缺省值（`Default`）开箱即有稳定动力学。 |
| 易维护性 | 纯函数（`habitat_share` / `capacity_of` / `births` / `deaths` / `predation` / `migration_quota`）与状态机（`Work` / `migrate`）分离，方程可逐条单测；取整方向在函数文档里逐条写明。 |
| 易拓展性 | 新增物种只需扩展 `Species` 枚举与 `PREDATION` 表（数组长度由 `SPECIES_COUNT` 驱动）；新增关系只改常量表，不动算法。 |
| 易迭代性 | 报告段 `TickReport.population` 与 delta 段解耦，加字段不影响既有回放路径；`VERSION` 单点升降。 |
| 健壮性 | 全程饱和运算 + `min` 夹紧；禁用短路保证「关掉该层 == 旧基线」；预算 fail-closed + 快照回滚。 |
| 安全 | 生产代码零 `unwrap/expect/panic!/todo!/unsafe/println!`；`#![forbid(unsafe_code)]` 不变；无新增依赖。 |

## 9. 取舍记录

1. **存量放 `WorldSim` 还是只放 delta？** 既有验收要求 `reverse_delta` 之后世界与 tick 前逐位相同（`text/unit/coupling.rs:485`、`text/unit/weather_river.rs:807`），所以种群必须既进 `WorldSim.population`（可被撤销）又进 `SimulationDelta`（可被重放）。只放 delta 会让 `reverse` 无法复原。
2. **`death == 0` 是否合法？** 一度设计成 `new` 拒绝 0 死亡，后来改为允许：`deaths(N, 0) ≡ 0` 无需除零保护，而且「无自然死亡」世界是验证「精确长到 K 就停住」的唯一干净构造。改为不可失败的 `const fn new`。
3. **拥挤损失取一半还是全部？** 取一半 + 向上取整：既避免生境消失时瞬杀（观感与数值都更平滑），又保证有限 tick 内精确归零。
4. **单一「增长率」还是「出生 + 死亡」两条？** 拆成两条：捕食者与猎物需要不同的死亡率，且 `death = 0` 的边界要靠独立项表达。
5. **迁徙配额读 `after` 还是读 `mobile`？** 读 `mobile`（已扣本格迁出、未含迁入）：否则迁出量写进记录却不落到状态，`is_closed()` 必失败，且同 tick 会重复搬运。
6. **余数给谁？** 给固定邻居顺序的第一个有空位者（`-x` 优先），不做「按 index 大小」或「按剩余空位比例再分」——前者依赖遍历顺序、后者会引入第二次取整误差。

## 10. 未覆盖的边界

* **垂直方向不迁徙**：`horizontal_neighbors()` 只给 4 个水平邻居，种群不跨 `y`（洞穴/树冠/水下分层未建模）。
* **无年龄结构**：所有个体同质，没有幼体/成体、没有孵化延迟；出生在当 tick 即可被捕食。
* **无疾病/灾变**：只有自然死亡、饥饿与捕食三种减少来源，没有瘟疫、火、寒潮直接杀灭（天气层目前只调制水文与侵蚀）。
* **捕食者不吃杂食**：`PREDATION` 只覆盖 `Hunter→Grazer` 与 `Omnivore→Grazer`，`Hunter→Omnivore` 未开放。
* **迁徙是「扩散」不是「寻路」**：只看邻格剩余空位与生境压力，没有长程迁徙、没有障碍/地形代价、没有迁徙路径的显式记录。
* **无种间竞争项**：草食与杂食共享植被承载力但是没有显式的竞争扣减（草食吃植被、杂食按 `24576/C` 折算，属于隐式竞争）。
* **报告不含逐格时间序列**：`TickReport.population` 只给全局每物种总量与流量，逐格历史需要消费方自己累积 `population_deltas`。
