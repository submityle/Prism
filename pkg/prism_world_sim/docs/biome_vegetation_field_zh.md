# 生物群系判定与植被覆盖场（prism_world_sim 0.1.0）

本文记录 `pkg/prism_world_sim/src/biome.rs`（群系梯级）与 `src/vegetation.rs`（植被覆盖场）的设计：
气候（气温 / 降水）、地形（海拔 / 坡度）如何确定性地得到**群系**与**覆盖率**，覆盖率又如何以 `growth_gate`
进入生态阶段的潜在增长。所有断言在 `text/unit/biome_vegetation.rs`（15 个用例），与既有
[气候 / 季节场](climate_season_field_zh.md)、[生态 ↔ 水文耦合](ecology_hydrology_coupling_zh.md) 共用同一套定点口径。

不变量（全部由可执行断言守住）：

1. **全整数**：群系判定与覆盖推导只用 `i32` / `u32` / `u16`，无浮点、无 `HashMap` 迭代、无时钟。
2. **纯函数**：一格覆盖只是 `(气候快照, 上一 tick 末态生态, 水文地形, config)` 的整数函数，不写任何状态。
3. **中性即恒等**：`growth_gain = 0` 时 `growth_gate == 65_535`，`apply_coefficient(x, 65_535) == x`，
   故"关闭植被"逐位等于未接植被的旧生态基线（结构性事实，非经验拟合）。
4. **反馈延迟一 tick**：植被读上一 tick 末态生态与当 tick 气候，生态读当 tick 植被，两条边不同向同一 tick 的写入，tick 内依赖图仍是 DAG。
5. **四项预算 fail-closed**：cells / work / entries / output_bytes 四维，在推导第一格之前准入，越界零写入且不推进 tick。

## 1. 群系梯级（`biome.rs`）

`classify(BiomeSample { temperature_mdeg_c, precipitation_mm, altitude_m, slope_milli }) -> Biome`，
**固定梯级首匹配**：从上到下第一个命中的规则即结果。并列规则因此不是"枚举顺序的偶然"，而是下面这张写死的表。

| # | 规则（按顺序求值，命中即返回） | 群系 | `base_cover` |
|---|---|---|---|
| 1 | `temperature_mdeg_c < -5_000` | `IceSheet` 冰原 | 0 |
| 2 | `altitude_m >= 3_000` **且** `slope_milli >= 300` | `AlpineBareRock` 高山裸岩 | 500 |
| 3 | `temperature_mdeg_c < 5_000`（冷带，先于湿地） | 降水 `< 1_000` → `Desert`，否则 `Tundra` | 1_000 / 8_000 |
| 4 | `precipitation_mm >= 8_000` **且** `slope_milli < 20` | `Wetland` 湿地 | 65_535 |
| 5 | `precipitation_mm < 1_000` | `Desert` 沙漠 | 1_000 |
| 6 | `temperature_mdeg_c < 12_000` | 降水 `>= 2_500` → `BorealForest`，否则 `Grassland` | 45_000 / 30_000 |
| 7 | `temperature_mdeg_c >= 22_000` | 降水 `>= 2_500` → `TropicalRainforest`，否则 `Savanna` | 65_000 / 26_000 |
| 8 | 其余（温带） | 降水 `>= 2_500` → `TemperateForest`，否则 `Grassland` | 55_000 / 30_000 |

共 10 类，`BIOME_COUNT = 10`，`Biome::index()` 就是声明序 0..9（`IceSheet = 0` … `TropicalRainforest = 9`）。

判定的三处并列（tie）约定，全部用"单侧严格"写死，绝不依赖枚举顺序：

* **冷带优先于湿地**：`temperature < 5_000` 先判，所以 `(0 °C, 8 000 mm)` 是 `Tundra` 而不是 `Wetland`；
  只有越过冷带的 `(5 000, 8 000, 0, 0)` 才是 `Wetland`。
* **冰原严格**：`-5_001` 是冰原，`-5_000` 已经不是（落到 `Tundra`）。
* **高山需要两条同时满足**：`(3 000 m, 300)` 是高山裸岩，`(3 000 m, 299)` 与 `(2 999 m, 300)` 都不是。
* 其余含界侧：湿地降水 `>= 8_000` 含、湿地坡度 `< 20` 不含、森林降水 `>= 2_500` 含、沙漠降水 `< 1_000` 不含、
  苔原气温 `< 5_000` 不含上界、北方林气温 `< 12_000` 不含、热带气温 `>= 22_000` 含。

`base_cover` 单调性（后面单调性证明要用）：沿温度带非降（冰原 0 → 苔原 8 000 → 北方林 45 000 → 温带 55 000 → 热带 65 000），
沿降水带非降（沙漠 1 000 → 草原 30 000 → 森林 45 000/55_000/65 000），湿地 65_535 是全局上界。

## 2. 覆盖公式（`vegetation.rs`）

```text
slope_milli(c)  = max over 4 horizontal neighbours of |elevation(c) - elevation(n)| * 1_000    // 无邻居 = 0
                  saturating，再钳到 SLOPE_CEILING_MILLI = 2_000
slope_share(s)  = 65_535 - min(s, 2_000) * 65_535 / 2_000                                       // 0 坡度 = 65_535，2 000 及以上 = 0
vigor(c)        = apply_coefficient(biomass(c) * 65_535 / capacity(c), fertility(c))             // capacity = 0 / 域外 = 0

biome                                  = classify(sample)
base                                   = apply_coefficient(biome.base_cover(), base_gain)
ecological                             = apply_coefficient(vigor, ecology_gain)
content                                = min(base + ecological, 65_535)                          // 上界就在这里夹住
shading                                = blend_coefficient(slope_gain, slope_share(slope))
cover                                  = apply_coefficient(apply_coefficient(content, shading), suitability)
growth_gate                            = blend_coefficient(growth_gain, cover)
```

* **上下界**：`base`、`ecological` 都是 `0..=65_535`，`content` 用 `saturating_add` 再 `min(65_535)`，
  `shading`、`suitability` 都是 `0..=65_535`，两次 `apply_coefficient` 只会让结果变小，所以 `cover ∈ 0..=65_535` 是结构性成立的。
  饱和证据：湿地 `base = 65_535` 与 `vigor = 65_535` 同时全开，`base + ecological = 131_070`，夹到 `65_535`，覆盖仍是 `65_535`（不是 131 070）。
* **`1_000` 毫单位坡度 = 每格升高 1 米**，因此 2 米以上的坡把覆盖压到 0：陡壁不长植被。
* **维数**：像元尺寸不进入公式，坡度已用"每格高差"归一，故覆盖与 cell 大小无关。

### 单调性（证明思路，测试逐档量化）

覆盖是四段的**复合**，每一段单独单调：

1. `suitability = thermal(T) * min(P, 6_000) / 65_535`，对 `P` 单调非减（`thermal` 与 `P` 无关）；
2. `classify` 的 `base_cover` 沿降水带与温度带都非减（§1 末尾），且梯级把"更湿/更暖"映射到 `base` 不更小的类；
3. `apply_coefficient` 对第一个参数单调非减（`floor` 保序），`blend_coefficient(gain, ·)` 对第二个参数单调非减；
4. `min(base + ecological, 65_535)` 对两项都单调非减。

于是"降水↑ ⇒ cover 不降"是上述四段的复合；"温度进入适宜窗 ⇒ cover 不降"同理（`thermal` 在窗内单调递增）。
降温方向只在适宜窗右侧成立：越过 `20 °C` 最优后 `thermal` 递减，而此时群系仍可能跳到 `base` 更高的热带雨林，
所以 `22 000 → 21 999` 这一档覆盖会**上升**（热带雨林 65 000 的 `base` 抵消了热量损失）；测试因此把降序断言限制在
`temperature >= 22_000`（同一热带带内）。

实测（`temperature = 20_000`、平坡、无生物量、`VegetationConfig::new(65_535, 0, 65_535, 65_535)`）：

| 降水 mm | 群系 | cover | | 降水 mm | 群系 | cover |
|---|---|---|---|---|---|---|
| 0 | Desert | 0 | | 2_500 | TemperateForest | 22_916 |
| 250 | Desert | 41 | | 3_000 | TemperateForest | 27_499 |
| 500 | Desert | 83 | | 4_000 | TemperateForest | 36_666 |
| 1_000 | Grassland | 4_999 | | 5_000 | TemperateForest | 45_832 |
| 1_500 | Grassland | 7_499 | | 5_999 | TemperateForest | 54_990 |
| 2_000 | Grassland | 10_000 | | 6_000 | TemperateForest | 55_000 |
| 2_499 | Grassland | 12_494 | | 7_999 | TemperateForest | 55_000 |
| | | | | 8_000 | Wetland | 65_535 |
| | | | | 65_535 | Wetland | 65_535 |

温度 ramp（`P = 6_000`，其余同上）：`-40 000 → 0`(Ice)、`-5 001 → 0`(Ice)、`-5 000 → 1 333`(Tundra)、`0 → 2 666`、
`4 999 → 3 999`、`5 000 → 22 499`(Boreal)、`11 999 → 32 997`、`12 000 → 40 333`(Temperate)、`15 000 → 45 832`、
`20 000 → 55 000`（最优）、`21 999 → 51 335`、`22 000 → 60 666`(Tropical)、`30 000 → 43 333`、`40 000 → 21 666`。

坡度 ramp（`20 °C`、`6 000 mm`）：`0 → 55 000`(share 65 535)、`20 → 54 450`(64 880)、`100 → 52 250`(62 259)、
`300 → 46 750`(55 705)、`500 → 41 250`(49 152)、`1 000 → 27 500`(32 768)、`2 000 → 0`。

生态 vigor ramp（`ecology_gain` 也全开）：`0 → 55 000`、`1 000 → 56 000`、`10 000 → 65 000`、`32 768 → 65 535`、`65 535 → 65_535`。

## 3. 耦合：延迟一 tick，双向但不成环

```text
tick t:
  1. climate  = ClimateField::try_build(config, t, domain, budget.climate)        // 纯函数
  2. vegetation = VegetationField::try_build(vcfg, climate, ecology@t-1, hydrology@t-1, budget.vegetation)
  3. routing → erosion → transport → nutrient                                     // 读 cover@t-1
  4. ecology.update(..., vegetation)  // potential *= growth_gate@当 tick（见下）
```

* 植被读的是 `self.ecology`（上一 tick 末态）与**当 tick** 的气候；生态读的是**当 tick** 的 `growth_gate`。
  两条边的方向不同：生态在植被之后写，植被在生态之前读，因此 tick 内没有"植被 → 生态 → 植被"的环。
* 生态公式唯一改动（`ecology.rs`）：

```text
potential = (fertility * moisture / 65_535) / growth_divisor
potential = apply_coefficient(potential, climate.suitability)      // 既有
potential = apply_coefficient(potential, vegetation.growth_gate)   // 新增（None 时跳过）
```

* 重放（`apply_delta`）在入口用 receiver 自身 pre-tick 生态 + 同 tick 气候重建**同一个** `VegetationField`（不占预算），
  因而生态校验里的 `potential` 逐位与生产一致；`reverse_delta` 不重算 `potential`（只校验 `biomass == after_biomass`
  与 `before_biomass <= capacity`），故加 gate 后无需改动。

稳定性实测（`text/unit/biome_vegetation.rs` 的十二格花园、60 tick、`terrain_neutral` 配置）：

* 相邻 tick 覆盖变化的最大值 **6 224**；结构上界 `(257 + 31 + 1) * 65_535 / 1 000 = 18 940`（257 = `65_535/255`、
  31 = `capacity/32`、1 = `65_535/65_535`），断言取 `<= 19 000`。
* 最长"符号交替"步数 **3**（即只有一次翻向），断言 `<= 4`；逐 tick 来回翻转的环需要 60 次翻向，因此可判定不存在振荡。

## 4. 四项预算（fail-closed）

| 维度 | 一格成本 | 12 格需求 | 说明 |
|---|---|---|---|
| `cells` | 1 | 12 | 推导格数 |
| `work` | `VEGETATION_WORK_PER_CELL = 6` | 72 | 四次系数应用 + 一次群系判定 + 一次缓存 |
| `entries` | 1 | 12 | `TickReport.vegetation` 的条目 |
| `output_bytes` | `VEGETATION_ENTRY_BYTES = 17` | 204 | 12 B 坐标 + 1 B 群系序号 `+` 2 B cover + 2 B gate |

* `VegetationBudget::from_work_units(work_units, output_records)`：
  `max_cells = min(work, output)`、`max_work = work * 6`、`max_entries = output`、`max_output_bytes = output * 17`，
  与气候的 `ClimateBudget::from_work_units` 同构；`TickBudget::with_vegetation_budget` 可显式覆盖。
* `admit` 顺序 `cells → work → entries → output_bytes`，首越界即返回 `VegetationBudgetExceeded { dimension, required, limit }`，
  由 `VegetationField::try_build` 在 `Vec::with_capacity` **之前**调用，因此被拒的 tick 一格都不推导。
* `step` 的 `SimulationError::VegetationBudgetExceeded { dimension, required, limit }` 会触发既有的快照回滚，
  `sim` 逐位不变、`current_tick()` 不前进（测试四维各减一断言）。
* `VegetationField::encode()` 是预算口径的落地：长度必须恰好等于 `requirement().output_bytes`（断言相等）。

## 5. 确定性与顺序无关

* 域 = 气候域（= `hydrology ∪ voxels ∪ ecology` 的坐标，按 `active_region` 过滤），气候已 `sort_unstable + dedup`，
  故植被天然有序、与输入顺序无关；测试用正序 / 逆序坐标建气候，再各建一次植被，`VegetationField` 与 `encode()` 逐位相等。
* 两遍运行逐位相同（同一 `WorldSim` 快照 → 同一 `TickReport`），断言直接比较 `TickReport` 与 `encode()`。
* `VegetationField::build` 的时间复杂度 O(n log n)（`binary_search` 查格），无 `HashMap`。

## 6. 可执行证据（`text/unit/biome_vegetation.rs`，15 个用例）

| 用例 | 断言 |
|---|---|
| `biome_threshold_table_spans_every_class` | 10 行样例覆盖 10 类，`BIOME_COUNT = 10`，声明序 = `index` |
| `biome_boundaries_take_the_documented_side` | 8 对跨界 ±1 单位落两侧；高山双界、冷带先于湿地、冰原严格 |
| `precipitation_ramp_is_monotone_with_measured_values` | 17 档前缀表逐档数字 + 单调 + 饱和 |
| `temperature_ramp_is_monotone_towards_the_optimum` | 15 档数字 + 窗内非降 + 热带带内非增 |
| `cover_is_clamped_below_the_ceiling` | `65_535 + 65_535` 夹到 `65_535`；全输入立方体扫掠在窗内、vigor 不降 |
| `steeper_terrain_never_carries_more_cover` | 7 档 `slope_share` / cover 数字 + 非增 + 封顶后为 0 |
| `ecological_vigour_never_lowers_cover` | 5 档 vigor ramp + `vigor_at` 组合正确 |
| `field_cover_matches_the_documented_formula` | 24 个相位上 `VegetationField` 与独立参考公式逐位相等 |
| `field_precipitation_sweep_is_monotone_and_phase_symmetric` | 赤道真实采样：降水 9 000 → cover 48 059、3 000 → 23 832；镜像相位逐位相同；按降水排序非降 |
| `coupled_ticks_keep_cover_changes_bounded_and_aperiodic` | 60 tick：`max|Δcover| = 6 224 ≤ 19 000`（钉死）、最长交替 3 ≤ 4、`budget.vegetation` 自洽 |
| `disabled_vegetation_reproduces_the_uncoupled_baseline` | 12 tick：`growth_gain = 0` 与"完全无植被"的 delta / voxels / hydrology / ecology / fragments / tick 逐位相同，且 gate 处处 65 535 |
| `every_vegetation_budget_dimension_is_rejected_by_one_unit` | 四维各减一被拒（dimension/required/limit 精确）、`sim` 逐位不变、tick 不前进；恰好够用时准入 |
| `vegetation_domain_is_order_independent_and_bit_identical` | 正序/逆序域 → 气候相等 → 植被相等 → `encode()` 相等；域按坐标排序 |
| `vegetation_encoding_matches_the_budgeted_bytes` | `encode().len() == output_bytes == n * 17`，`work == n * 6` |
| `vegetation_deltas_replay_and_reverse_exactly` | 3 tick 的 `apply_delta` / `reverse_delta` 逐位回放与还原 |

本地运行：

```sh
CARGO_TARGET_DIR=/private/tmp/prism-t-biome CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
  cargo test -p prism_world_sim --offline              # 66 passed
CARGO_TARGET_DIR=/private/tmp/prism-t-biome cargo test -p prism_world_sim --features persist --offline   # 71 passed
```

## 7. 未完成边界

* 群系只按"气温 / 降水 / 海拔 / 坡度"四输入判定，不含土壤母质、盐度、洋流、纬度带偏移；`base_cover` 是手写常量表而非拟合结果。
* 植被覆盖是**场的标量**（每 cell 一个 `cover` + 一个 `biome`），不含物种组成、物候、火 regime、生物量分池；`VegetationCell` 只暴露 `biome / cover / growth_gate`。
* 坡度只用 4 邻域一阶差分，不含曲率、坡向、汇水面积；2 m/格以上一律压到 0（陡壁），未做岩土边坡细分。
* 反馈只走 `growth_gate`（乘性、单标量），不含"植被改变侵蚀性 / 截留降水"的第二条回路；`retained_water` 仍只用上一 tick 的生态 `cover_at`。
* 预算 `output_bytes` 对应 `encode()` 的定长条目，尚未接入 `codec` 的版本化格式（`VERSION` 未变，植被不进 `SimulationDelta`，重放时重算）。
