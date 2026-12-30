# 朝向积分与位置修正转角（`prism_world_physics_bridge` v0.3.0）

## 1. 缺口

v0.2.0 之前，库侧**从不写朝向**：

- 速度层的冲量确实带角冲量（`world.apply_impulse(body, impulse, point)` 内部经
  `ForceAccumulator` 产生 `r × J`），`inverse_inertia_world` / `effective_mass` /
  `rolling_gain` 也都在用惯量张量；
- 但 `SdfContactCache::solve` 只写线速度，`position_pass` 只平移；
- 于是「盒子会翻倒」这件事完全依赖调用方：测试 harness 里的
  `integrate_pose` / `integrate_rotation` 各自偷偷积了一次 `q += ½ω⊗q dt`。
  一旦把 harness 的旋转去掉（本版本做的事），倾斜盒会永远保持初始 15° 并穿地，
  胶囊落地后也不会自己躺平。

本版本把旋转收回到库内，只留**一个**写回点。

## 2. 数值层与确定性口径

- 判定路径（SDF 采样、SAT、接触生成）仍是整数微米；**刚体姿态本身是 f32**，
  与本 crate 既有的线速度积分（`p += v dt`）同一数值层。朝向积分因此也用 f32，
  不使用 `SdfFixedBasis`（Q16.16 旋转矩阵，只能 `from_quat` 不能反向，
  慢转会被量化成常数，静置塔永远无法收敛）。
- 确定性来源：固定遍历顺序（`self.order`）、无时钟、无线程、无随机、
  无 fast-math；每个 tick 的运算序列只依赖输入状态。
- 两遍同输入逐位相同由 `two_runs_are_bit_identical`（含朝向四分量）与
  `a_sleeping_stack_keeps_its_orientation_bits` 断言。

## 3. 速度层：每 tick 一次四元数积分

`SdfContactCache::solve` 在速度迭代与位置轮都结束之后调用一次
`integrate_orientations`：

```
q ← normalize(q + ½ (ω, 0) ⊗ q · dt)        // 世界系角速度，前乘
```

- 只对**有解算接触**的可动体积分（`solve_points` 里出现的 handle，
  `sort_unstable_by_key(body_order)` + `dedup` 保证顺序稳定）；
- `ω == 0` 或结果与原四元数逐位相同则跳过（静置体不写、不产生 -0.0 抖动）；
- 非有限状态 → `NonFiniteState`；`set_orientation` 失败 → `InvalidBody`；
- 报告 `orientation_bodies`（本 tick 实际转动的刚体数）与
  `max_rotation_rad`（单 tick 最大转角 `|ω| dt`）。

## 4. 位置层：按刚体累积，轮末一次性施加

`position_pass` 的处理顺序是「逐见证平移 → 按 body 累积旋转 → 轮末施加」：

1. 每个见证仍按 `share = correction · compliance / total` **全额平移**，
   其中 `compliance = inv_mass + rotational_mass`，
   `rotational_mass(I, r, n) = n · ((I · (r × n)) × r)`（与 `effective_mass`
   用的是同一个表达式，两处不会漂移）。
2. 平移之后，该见证"本来还需要转多少"记为
   `limited_rotation(I, r, d, share) = limit_rotation_displacement(raw_rotation(I, r, d), |r|, 0.5·share)`，
   即 `θ = I⁻¹(r × d)` 再缩放到「旋转引起的见证位移不超过该见证自己份额的一半」。
   没有这个限制器，逆惯量 5000 的胶囊会把 0.8 mm 修正变成 0.4 rad（实测
   60°/tick 翻转，穿地 11.3 m）。
3. 同一刚体的所有见证旋转**求和**后每轮只施加一次
   （`clamp_rotation(Σθ, max_position_angle_rad)`，默认 0.35 rad）。
   理由：一个刚体对一个 manifold 的朝向只有一个，逐点施加会让胶囊两端反向
   枢转、互相打架；先求和则对称 manifold 自然抵消（平躺胶囊的旋转恰为 0），
   只有真正不对称的接触才转。
4. `orientation.enabled == false` 时完全不累积、不检查预算、不施加，
   逐位复现 v0.2.0 的纯平移行为。

## 5. 预算（fail-closed，减一即拒且状态逐位不变）

| 预算 | 字段 | 触发点 |
| --- | --- | --- |
| 转动刚体数 | `SdfOrientationConfig::max_bodies`（默认 4096） | `solve` 里 wake pass 之后、第一个冲量之前 |
| 单轮最大转角 | `max_position_angle_rad`（默认 0.35 rad） | `position_pass` 轮末 `clamp_rotation` |

- 计数口径与解算循环完全一致：跳过未匹配的接触、任一侧在睡眠中的接触、
  不可动刚体（`inv_mass == 0 && inv_inertia == 0`），同一刚体只计一次。
- 超限 → `SdfContactCacheError::OrientationBudgetExceeded { required, limit }`，
  在**任何位姿/速度/冲量写入之前**返回；`orientation_budget_rejects_before_any_rotation`
  用塔场景实测 `required = observed`、`limit = observed - 1`，并断言
  指纹（位置 + 朝向 + 线速度 + 角速度 + 冲量）逐位不变。
- `SdfOrientationConfig::DISABLED`（`max_bodies = 0`）必须整通道关闭，
  包括预算检查本身——否则关掉通道反而会被 0 上限拒绝。

## 6. 与滚动阻力的关系

滚动阻力通道（`SdfRollingConfig`、`g = a·((I⁻¹ + I⁻¹)a)`、`apply_torque_impulse`）
仍是独立的角冲量注入，本版本没有改它的公式：它表达「接触点没有滑移，但滚子仍在
减速」的现象，而本版本的朝向积分只负责把已经得到的 `ω` 变成姿态。
两者共用同一套惯量张量（`inverse_inertia_world`），不引入第二套角动力学。

## 7. 睡眠

`SdfSleepConfig` 的 `angular_speed_rad_s`（默认 0.05）与
`wake_angular_speed_rad_s`（默认 0.1）本来就是角速度判据；有了朝向积分之后，
姿态导数终于参与判定。入睡的刚体不再进入 `solve_points`，因此
`integrate_orientations` 与 `position_pass` 都不会碰它：
`a_sleeping_stack_keeps_its_orientation_bits` 让 8 个球跑 400 tick 全部入睡，
再跑 240 tick，断言四元数四分量逐位不变、指纹不变，且两遍运行相同。

## 8. 实测

| 场景 | 结果 | 解析对照 |
| --- | --- | --- |
| 实心球滚 8% 斜坡（`I = 2/5 m r²`） | a = 0.55878 m/s²，滑移 ≤ 2.7e-3 m/s | 5/7·g·sinθ = 0.55879 |
| 空心球滚同一斜坡（`I = 2/3 m r²`） | a = 0.47136 m/s²，滑移 ≤ 1.9e-3 m/s | 3/5·g·sinθ = 0.46938 |
| 15° 倾斜盒落地 | 5 tick 内落到面接触，末倾角 0.119°，4 个接触点 | 通道关闭时：永远 15.0°，穿地到 -63.9 m |
| 8 层塔 600 tick | 0.7421 m / 0.463° / 1.8e-3 m/s / 6.05 mm / 4.5e-3 m | 基线 0.7434 / 0.283° / 2.8e-3 / 3.81 mm / 6.3e-3 |
| 20 盒金字塔 600 tick | 0.4469 m / 0.388° / 3.3e-5 m/s / 1.26 mm / 3.5e-3 m | 基线 0.4469 / 0.409° / 8.5e-6 / 1.83 mm / 3.8e-3 |
| ECS 胶囊落静态盒 | 稳定高度 0.1167 m，朝向单位四元数 | 盒顶 0.10 m + 胶囊半径 0.02 m |

两种球的加速度比 0.55878 / 0.47136 = 1.1855，与解析比
(1 + 2/3)/(1 + 2/5) = 1.1905 相差 0.4%：忽略惯量张量的实现会让两个数相同。

## 9. 测试清单

- `text/unit/sdf_contact_cache.rs`
  - `a_rolling_sphere_follows_v_equals_omega_r_and_the_analytic_acceleration`
  - `a_sleeping_stack_keeps_its_orientation_bits`
  - `tilted_box_falls_flat_within_three_hundred_ticks`（改用库内旋转）
- `text/unit/sdf_stack_stability.rs`
  - `orientation_budget_rejects_before_any_rotation`
  - `eight_box_tower_stands_for_six_hundred_ticks` / 金字塔用例（阈值不变，实测更新）
- `text/integration/sdf_ecs_schedule.rs`
  - `installed_schedule_simulates_a_capsule_on_a_box`（胶囊落地不再翻转）
