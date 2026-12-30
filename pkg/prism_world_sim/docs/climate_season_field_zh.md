# 气候 / 季节场（prism_world_sim 0.1.0）

本文记录气候场（`pkg/prism_world_sim/src/climate.rs`）的设计：气温与降水如何由**纬度 / 海拔 / 季节相位**确定性生成，
又如何作为系数接入既有的 routing → erosion → transport → nutrient+ecology 阶段。

不变量（全部由 `text/unit/climate.rs` 的可执行断言守住）：

1. **无时钟、无随机**：相位只由 `tick` 与 `ClimateConfig::phase_step_mdeg` 决定。
2. **纯函数**：一格的气候只是 `(config, tick, coord)` 的函数，绝不读取仿真状态，因此不存在"气候读状态、状态又读气候"的同 tick 环。
3. **逐位确定性**：同一输入两遍运行，`TickReport` 逐字段相等；格点输入正序 / 逆序（含重复坐标）得到完全相同的场。
4. **守恒不破**：接入气候后 `eroded == deposited + exported` 与总水量记账仍成立。
5. **中性即恒等**：系数取 `NEUTRAL_COEFFICIENT = 65_535` 时，每个接入点的整数结果与未接气候时逐位相同。

## 1. 时间轴：季节相位只由 tick 驱动

```text
phase(t) = (t * phase_step_mdeg) mod 360_000         // 单位：毫度，360_000 = 一整年
Season   = phase / 90_000                            // 0=夏 1=秋 2=冬 3=春（北半球）
```

* `phase_step_mdeg = 0` 时相位恒定（`ClimateConfig::frozen()`），用于"气候冻结 = 不回归"的对照。
* 乘法用 `u128` 完成再取模，`tick = u64::MAX` 也不会溢出（有断言）。
* 约定 **phase 0 = 北半球夏至**（`annual_cosine(0) = +1_000_000`），所以 0/90/180/270 分别落在夏/秋/冬/春四季中点。
* 跨年回绕是取模的直接结果：`phase(t + 360_000/step) == phase(t)`，`tick 360 → phase 0`（`step = 1_000` 时一年 360 tick）。

## 2. 定点口径

| 物理量 | 单位 | 类型 | 含义 |
| --- | --- | --- | --- |
| 相位 | 毫度 (mdeg) | `u32` | 360_000 为一整年 |
| 纬度 | 毫度 | `i32` | ±90_000，正为北 |
| 海拔 | 米 | `i32` | 相对 `sea_level_y`，钳在 ±10_000 |
| 气温 | 毫摄氏度 (m°C) | `i32` | `28_000 = 28.000 °C`，钳在 ±90_000 |
| 降水 | 毫毫米 / tick | `u32` | `9_000 = 9.0 mm`，只用于系数换算与报表 |
| 系数 | `0..=65_535` | `u16` | 65_535 = 1.0 = 中性 |
| 余弦 | 微单位 | `i64` | ±1_000_000 |

`annual_cosine(phase)` 的实现（`climate.rs`）：

```text
p = phase mod 360_000
若 p >= 180_000: p -= 180_000, sign = -1        // cos(x+180°) = -cos(x)
若 p >  90_000 : p = 180_000 - p, sign = -sign  // cos(180°-x) = -cos(x)
rad   = p * 1_745_329 / 100_000                 // 毫度 → 微弧度
sq    = rad * rad / 1_000_000
sum   = 10^6, term = 10^6
for n in 1..=6:
    term = -(term * sq / ((2n-1) * (2n) * 10^6))   // 交替级数，整数逐项收敛
    sum += term
return clamp(sign * sum, -10^6, 10^6)
```

端点精确：`cos(0) = 1_000_000`、`cos(180_000) = -1_000_000`；`|cos(90_000)| <= 4`、`cos(45_000) ∈ [707_100, 707_112]`。
折叠是**对称**的，所以 `cos(90_000) == cos(270_000)`，四季降水在春秋严格相等。

## 3. 气温场

```text
lat       = clamp(z * latitude_per_cell_mdeg, -90_000, +90_000)
alt       = clamp((y - sea_level_y) * meters_per_cell, -10_000, +10_000)   // 米
mean(lat) = 28_000 - (28_000 - (-30_000)) * |lat| / 90_000                 // 赤道 28 °C，极地 -30 °C
lapse     = alt * 6_500 / 1_000                                            // 6.5 °C / km
amp(lat)  = 15_000 * |lat| / 90_000                                        // 极地 ±15 °C，赤道 0
phase_lat = lat < 0 ? (phase + 180_000) mod 360_000 : phase                // 南半球差半年
T         = clamp(mean - lapse + amp * cos(phase_lat) / 10^6, -90_000, 90_000)
```

性质（均有断言）：

* 沿 `z`（北半球）单调不增；沿 `-z`（南半球）向极单调不增；沿 `y`（海拔）单调不增。
* 赤道恒为 `28_000`，与相位无关；北半球极地 phase 0 为 `-15_000`、phase 180 为 `-45_000`，南半球正好相反（`T(z, φ) == T(-z, φ+180°)`）。
* 任何相位下极地都严格冷于赤道（`-45_000 <= T_pole <= -15_000 < 28_000`）。

## 4. 降水场

```text
base(|lat|) 分段线性： (0°, 12_000) → (30°, 3_000) → (60°, 6_000) → (90°, 500)
factor       = 32_768 + cos(phase_lat) * 16_384 / 10^6        // 0.25（冬至）… 0.75（夏至）
seasonal     = base * factor / 65_535
drying       = max(alt, 0) / 100 * 1_000                      // 每 100 m 少 1.0 mm
P            = seasonal -| drying                             // 饱和减，不会为负
```

性质：赤道 phase 0 恰为 `9_000`（= 12_000 × 0.75），北极 phase 0 为 `375`（= 500 × 0.75）；沿 `y` 单调不增；赤道夏 > 赤道冬。

## 5. 三个系数与"中性即恒等"

```text
runoff       = 26_214 + (65_535 - 26_214) * min(P, 9_000) / 9_000        // 0.4 … 1.0，对 P 单调不减
erodibility  = 6_553  + (65_535 - 6_553)  * (clamp(T,-10_000,+10_000) + 10_000) / 20_000   // 0.1 … 1.0
suitability  = thermal(T) * min(P, 6_000) / 65_535
thermal(T)   = T 在 [20_000 - 30_000, 20_000 + 30_000] 内为线性窗，窗外为 0
coefficient  = blend_coefficient(gain, raw) = 65_535 - gain * (65_535 - raw) / 65_535
```

`blend_coefficient` 的两个端点都是**精确**的：`gain = 0 → 65_535`（恒等），`gain = 65_535 → raw`。
这正是"气候冻结不回归"的结构性原因：`ClimateConfig::frozen()` 的三个 gain 都是 0，三个系数全部等于 65_535，
而 `apply_coefficient(value, 65_535) == value`，于是每个接入点的整数中间量与未接气候时逐位相同。

`apply_coefficient(value, c) = value * c / 65_535`（`u64` 中间量，向下取整）。

## 6. 接入点与延迟策略

一个 tick 内的顺序不变，气候只是三处读操作的系数：

```text
tick += 1
1. 建气候场（纯函数，最先做，见 §7 预算）
      climate = ClimateField::try_build(config, tick, domain, budget.climate)
2. routing（水文）
      retained  = retained_water(available, cover，← 上一 tick 末态 cover)
      available = available - retained
      available = apply_coefficient(available, climate.runoff)     ← 新接入
      amount    = min(available, quarter, slope_limit, free)
3. erosion（体素）
      removable = apply_coefficient(water / water_cost, climate.erodibility)   ← 新接入
      removed   = min(mass, removable, max_erosion, hardness + 1)
4. transport（纯函数，不变）
5. nutrient → ecology
      potential = (fertility * moisture / 65_535) / growth_divisor
      potential = apply_coefficient(potential, climate.suitability)           ← 新接入
```

**延迟策略**：气候本身是 feed-forward（只依赖 `config, tick, coord`），既不读 `cover` 也不读水量，
所以"降水↑→产流↑→侵蚀↑→cover↓→产流↑"的放大环里那一跳**仍然只有既有的 cover 那一处**，依旧用上一 tick 末态，
气候并没有新增同 tick 正反馈。既有 `cover` 延迟行为由 `coupling_evidence::feedback_loop_is_delayed_one_tick_and_bounded` 继续守住。

**重放**：`apply_delta` 用 `delta.tick` 与自身 tick 前的定义域重建同一个气候场（纯函数的直接结果），
因此 `apply_delta` 重算出的 `expected_amount` / `expected_removed` / `expected_after` 与正向执行逐位一致；
`reverse_delta` 沿用既有"改回 tick-1"的语义。两者都有断言（`climate_deltas_replay_and_reverse_exactly`）。

## 7. 三项预算（fail-closed）

```text
ClimateRequirement { cells, work, entries }
    cells   = 去重后格点数
    work    = 1 + 4 * cells            // 1 次相位推进 + 每格 4 单位采样
    entries = cells

ClimateBudget { max_cells, max_work, max_entries }
    from_work_units(work_units, output_records)
        max_cells   = min(work_units, output_records)   // 一格同时消耗 1 work 与 1 条目
        max_work    = 1 + 4 * work_units
        max_entries = output_records
    admit(required): cells → work → entries，任一越界返回 ClimateBudgetExceeded{ dimension, required, limit }
```

* `TickBudget::new(work, output, dirty)` 自动派生气候预算，因此"work/条目"两项与既有预算**同源**；
  `TickBudget::with_climate_budget` 可显式覆盖（只收紧或放宽这一项）。
* 检查点在最前：`run_tick` 先做 `sort + dedup` 得到去重域，`admit` 通过后才开始采样，
  而 `self.tick = tick` 与所有字段写入都在其后。越界时 `step` 返回 `SimulationError::ClimateBudgetExceeded{..}`，
  世界**零写入**（`sim == before`、`current_tick()` 不变），因为 `step` 的 rollback 快照也覆盖了气候路径。
* 三项各减一的用例：`(3, 257, 64)`→Cells 4>3、`(4, 16, 64)`→Work 17>16、`(4, 257, 3)`→Entries 4>3，全部拒绝且状态不变。

## 8. 守恒与确定性证据

* **质量**：`eroded_mass == deposited_mass + exported_mass`（5 个相位 × 5 tick 全组参数通过）。气候只缩放"可移走量"，不改变 transport 的记账方式。
* **水量**：`total_water(t) == total_water(0) - Σ removed_mass * water_cost`（同一用例逐 tick 断言）。
* **逐位确定性**：两遍相同的 6 tick 运行 `TickReport` 相等；正序 / 逆序 / 含重复坐标的格点输入得到相同 `ClimateField`。
* **状态无关**：湿格（水 = capacity/2）与全干（水 = 0、biomass = capacity）两个世界在同一 tick 的气候场**完全相等**，而 `flow_deltas` 不同 —— 证明气候不是状态的函数，也就不构成同 tick 反馈。
* **不回归**：`slope(None)` 与 `slope(Some(ClimateConfig::frozen()))` 5 tick 的 `delta` / `coupling` / `dirty_regions` / `budget.work_units` / `output_records` / `sediment_units` 全等，最终 hydrology / voxels / ecology / fragments 全等。

## 9. 可观察

* `TickReport.climate: Option<ClimateField>`：`mean_temperature_mdeg_c()`（均值，`div_euclid` 向负无穷取整）、
  `total_precipitation_mm()`（对采样格求和，`u64`）、`season()` / `season().index()`（0..3）、`phase_mdeg()`、`tick()`、
  `cell_count()`、`get(coord)` 取单格明细（含纬度/海拔/温/降水/三系数）。
* `BudgetUsage.climate: ClimateRequirement`：本 tick 实际消耗的三项，便于断言预算确实被计入。
* 未配置气候时 `TickReport.climate` 为 `None`、`BudgetUsage.climate` 为 `ZERO`，既有调用方的语义不变。

## 10. 季节边界与连续性判据

* 四季切换：`Season::of_phase(0/90_000/180_000/270_000) = 夏/秋/冬/春`，`index()` 为 0..3；
  `phase = 359_999` 仍是春，`phase = 360_000` 折回 0（夏）。
* 跨年回绕：`phase(t)` 严格按取模定义，故 `phase(t + 360_000/step) == phase(t)`；`step = 1_000` 时 tick 0 与 tick 360 的
  `cells()` 完全相等（逐年周期场）。
* **连续性判据**：`annual_cosine` 在微单位下是 1-Lipschitz 的，即 `|cos(φ+δ) - cos(φ)| <= δ`（δ 为微弧度，`1° = 17_454 µrad`）。
  由此推得场的一阶差分界：

  ```text
  |ΔT|      <= amp_max(15_000) * 17_454 / 10^6  ≈ 261.8  → 断言 <= 264   m°C / 1° 相位
  |ΔP|      <= base_max(12_000) * 16_384 * 17_454 / 10^6 / 65_535 ≈ 52.4 → 断言 <= 64  mmm / 1° 相位
  ```

  也就是按 `step = 1_000`（1°/tick）推进一整年，逐 tick 相邻差都不超过上面两界，且首尾（tick 0 与 360）逐位相等 ——
  没有跳变，也没有累积漂移。`step` 更大时界按 `step` 线性放大（`phase_advance_never_jumps` 用固定公式校验这一点）。
* 极地 / 赤道极值：赤道 `28_000` 恒定；北半球极地 phase 0 `-15_000`、phase 180 `-45_000`；南半球相反；赤道降水 phase 0 恰为 `9_000`，极地 phase 0 恰为 `375`。

## 11. 测试清单（`text/unit/climate.rs`，20 个用例）

| 用例 | 守的不变量 |
| --- | --- |
| `annual_cosine_hits_the_quarter_cardinals_and_wraps_exactly` | 端点精确、对称折叠、周期 360_000 |
| `phase_advance_never_jumps` | 相位差分上界公式、回绕处不跳 |
| `season_quarters_switch_and_indices_are_stable` | 四季切换与索引 |
| `phase_wraps_on_the_explicit_tick_only` | 只由 tick 驱动、`u64::MAX` 不溢出 |
| `climate_field_is_bit_identical_across_runs_and_orders` | 逐位相同 + 正逆序/重复坐标 |
| `temperature_is_monotone_in_latitude_and_altitude` | 纬度/海拔单调、半球镜像 |
| `polar_and_equatorial_extremes_have_exact_values` | 极值常数表 |
| `precipitation_falls_with_altitude_and_is_driest_at_the_pole` | 降水随海拔降、极地最干 |
| `more_precipitation_admits_more_runoff` | 降水↑→产流↑（固定 cover） |
| `climate_gates_erosion_at_the_poles` | 极地冻结区不侵蚀、赤道侵蚀更强 |
| `neutral_coefficients_are_the_identity` | gain 0 ⇒ 恒等 |
| `frozen_climate_reproduces_the_uncoupled_baseline` | 气候冻结不回归基线 |
| `climate_summary_is_reported_on_every_tick` | 报表摘要（均温/总降水/季节索引）与实际格点自洽 |
| `climate_preserves_the_mass_and_water_ledgers` | `eroded == deposited + exported`、水量记账（5 组参数） |
| `each_climate_budget_dimension_fails_closed_before_any_write` | 三项预算越界零写入 |
| `derived_climate_limits_follow_the_tick_budget` | 派生预算与 `TickBudget` 同源、边界可入 |
| `climate_deltas_replay_and_reverse_exactly` | 重放/回滚逐位一致 |
| `climate_sample_never_depends_on_the_state_it_steers` | 场与状态无关（无同 tick 环） |
| `two_identical_climate_runs_agree_bit_for_bit` | 整份 `TickReport` 逐位相同 |
| `field_values_evolve_continuously_across_a_year` | 一年逐 tick 连续性 + 逐年周期 |

真实执行结果见提交说明：`cargo test -p prism_world_sim --offline` 51 个通过，追加 `--features persist` 后 56 个通过。

## 12. 决策点与未完成边界

* **为什么用整数泰勒而不是查表**：查表要额外的常数表（体积与"哪条边"的争议），6 项整数泰勒在微单位下最大误差 < 5 µ，
  足以让四季对称严格成立（`cos(90_000) == cos(270_000)`），且不需要 `f32/f64`（crate 是 `no_std` 且禁用浮点）。
* **为什么相位 0 定在夏至而不是春分**：`annual_cosine(0) = +1` 让"夏"对应最大余弦，四个世纪的断言读起来最直白；
  四季索引仍是 `phase / 90_000`，与选择无关。
* **为什么把三处系数化而不是直接改常数**：系数化让"中性即恒等"成为结构性事实（`apply_coefficient(x, 65_535) == x`），
  因而"气候冻结 = 逐位等于上一轮基线"不需要特判。
* **为什么 `max_cells` 取 `min(work, output)`**：采样一格同时消耗 1 work 与 1 条目，取更紧的那个才与既有 `TickBudget`
  的两维语义一致；否则会出现"work 允许、条目不允许"的隐式叠加限制，难以解释。
* **未完成 / 刻意不做**：气候格点仍是稀疏点集（定义域 = 水文 ∪ 体素 ∪ 生态的坐标并集），没有做区域栅格化；
  风场、洋流、CO₂ 等更高阶耦合未纳入；`SimulationDelta` 的持久化布局未改动（气候是派生量，不进 delta，
  由 `delta.tick` 重建），因此 `codec.rs` / `persist.rs` 与 `VERSION` 均未触碰。
