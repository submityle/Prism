# prism_world_physics_bridge 水面浮力与流体阻力通道设计

- 影响 crate：`prism_world_physics_bridge`（不新增依赖）
- 代码：`src/sdf/hydrodynamics.rs`（1328 行）
- 证据：`text/unit/sdf_hydrodynamics.rs`（13 项，1054 行）
- 里程碑：物理从「刚体–刚体 / 刚体–地形」扩到「刚体–液体」，且液体默认关断

## 0. 目标与不变量

物理侧此前完全没有液体：作者把刚体放进湖里，它会像水面不存在一样穿过去。本设计补上
这条缺失的力通道，同时守住四条不变量：

1. **默认关断**：`SdfHydroConfig::DISABLED` 是默认配置，`solve` 返回全零报告、一次写都不做。
2. **零侵入既有接触解算**：不改写 `SdfContactKey`、不占用接触槽位、不吃接触预算、
   不碰暖启动冲量表。这条是结构性的，见 §8。
3. **全整数决策路径**：只有最后一步把 `mm/s` 写回世界的 `Vec3`（米）时过一次 `f64 → f32`，
   所以「同一 tick 跑两遍逐位相同」是算术性质而不是编译器浮点收缩的运气。
4. **预算 fail-closed**：三维预算在**任何状态变更之前**检查，差一即拒，拒绝后世界与通道
   已发布状态逐位不变。

## 1. 为什么是独立通道，而不是 `SdfContactCache` 里的一个字段

两者是不同形态的问题，失败模式互斥：

- 接触解算是**位移问题**，必须收敛：迭代次数、位置轮数、流形修正都是「多迭代一点更准」。
- 水动力是**力累加问题**，必须有界：浮力与阻力每 tick 只该作用一次，多算一次就是多一份冲量。

放进同一个容器会互相污染：水动力预算拒绝会留下一个「解到一半」的接触岛；接触迭代预算
变化会静默改变浮力结果。因此本模块自带 `begin_tick` / `solve` / `end_tick` 生命周期
（与 `SdfContactCache` 同形，错误变体 `TickAlreadyOpen` / `TickNotOpen` / `SolveAlreadyPerformed`
同义），但状态、预算、槽位完全独立。

另外，`prism_physics_core::aero` 已有一条 **f32** 的 aero 浮力路径
（`aero::fluid::FluidPlane` + `apply_buoyancy` 的 N³ 体素求积，需 `AeroModel::water_plane`
与 `aero_pass_authority`）。本模块刻意不复用它：那条路径是 `Real` 浮点、需要 aero 通道
授权、且契约里没有 fail-closed 预算；bridge 的契约是整数定点 + 预算 fail-closed。
两者不是替代关系，aero 那条面向飞行器气动，本条面向关卡里的水体。

## 2. 水面采样输入接口

宿主提供水面，通道只调用一次：

```rust
pub trait SdfHydroSurface {
    fn sample_water(&self, point_mm: [i64; 3]) -> SdfHydroSample;
}

pub struct SdfHydroSample {
    pub level_mm: i32,        // 水面高度，毫米，世界系
    pub flow_mm_s: [i32; 3],  // 流体速度，毫米每秒
    pub density_kg_m3: u32,   // 流体密度
    pub wet: bool,            // false = 该点无水（陆地/无水格）
}
```

单位全是整数：位置毫米、水面高度毫米、流速毫米每秒、密度千克每立方米。`wet == false`
表示宿主此处无水，该体贡献恒为零（与 `level_mm` 低于体底等价，但语义更明确：能量化的
「干」不该靠高度比较兜底）。

**一次采样、快照求解**：通道每 tick 对每个活跃刚体在**体质心**处探一次，把结果存进
`SdfHydroBodyState::sample`；其后整条求解链只读这份快照。于是「同 tick 内水面固定」是
结构性质而不是口头约定——不存在第二个调用点能观测到另一个水位，一个会随时间变化的水面
无法让某个 tick 内部自相矛盾。测试 `the_surface_is_probed_exactly_once_per_body_per_tick`
用一个每被调用一次就抬升 `step_mm` 的 `Ladder` 面验证：两个 tick 共 4 次探针、
`levels = [2000, 3000]`，每个体恰好拿到自己的那一次。

`level_mm` / `flow_mm_s` 是 `i32`、`density_kg_m3` 是 `u32`：密度必须非负，高度与流速
可负（世界系原点任意）。密度上限 `SDF_HYDRO_MAX_DENSITY_KG_M3 = 30_000`（汞的两倍多），
超限的采样在 `evaluate` 阶段被 `InvalidSample { field: "density_kg_m3" }` 拒绝，而不是
让 `i128` 中间量悄悄变大。

## 3. 浮力近似与误差

### 3.1 模型

刚体被建模为**竖直棱柱**：底面积 `area_mm2`、高 `height_mm`，沿自身局部 `+Y` 立正；
自由液面是水平面。浸没高度取棱柱截面的深度积分：

```text
base_y      = centre_y - height / 2
h           = if wet { clamp(level_mm - base_y, 0, height) } else { 0 }
V           = area_mm2 * h                    // mm^3
```

对棱柱而言**一次乘法就是积分**：截面在 `h` 上恒定，没有需要求积分辨的东西（体素求积反而
会引入一个自己选的分辨率误差）。这也是选「竖直棱柱 + 深度积分」而不是「体素求积 / 包围盒
比例」的原因：

- 体素求积的误差与分辨率耦合，会在浮力里引入随体大小变化的抖动；
- 包围盒比例（`V = bbox * h/H`）对棱柱恰好等价，但对非棱柱形状没有定义；
- 棱柱深度积分对**棱柱**是精确解析值，且误差只来自「姿态被忽略」这一项，可单独界定（§3.3）。

### 3.2 Archimedes 的整数推导

记体重 `m_g` 克、流体密度 `rho` kg/m³、重力 `g` mm/s²、步长 `dt_us` 微秒：

```text
排开质量 [g]        = V * rho / 1e6
浮力     [g·mm/s²]  = 排开质量 * g
冲量     [g·mm/s]   = 浮力 * dt_us / 1e6
dv       [mm/s]     = 冲量 / m_g
                    = rho * V * g * dt_us / (1e12 * m_g)
```

整个模型就是**一个 i128 分子除一个 i128 分母**，一次 `checked_mul` 链 + 一次四舍五入除法
（`divide_round_half_away`）。`V == 0` 时提前返回精确的 `0`：不是「算出 0」，而是根本没有
除法路径，所以「完全出水 ⇒ 零冲量」不依赖任何舍入行为。

完全浸没时 `h == height`，代数塌缩为

```text
dv = g * dt * (rho / rho_body)     // rho_body = m_g / V
```

即解析值本身。实测：100 mm 立方（`V = 1e6 mm³`、`m = 500 g`、`rho = 1000`、`g = 9810`、
`dt = 16667 µs`）

```text
volume=1000000 mm3 dv=327 mm/s (analytic 327.0065) -> v.y=0.327 m/s
```

整数结果 `327` 与手工计算的 `(1e9 * 9_810 * 16_667 + 5e14/2) / 5e14` 断言相等，
相对误差 `0.0065/327.0065 = 2.0e-5`。

### 3.3 被忽略的姿态，误差上界

棱柱竖直立正、液面水平 ⇒ 刚体倾斜 `theta` 时真实浸没体积与模型值相差至多是棱柱与倾斜体
之间那块楔形的体积，其上界为

```text
|ΔV| <= (1 - cos theta) * height * area
```

模型**恒低估**排开体积（倾斜体的下边缘比直立体更低）。实测（100 mm 立方、质心 y = -20 mm、
体素参考值 `n³` 求积）：

| 倾角 | 模型 V (mm³) | 体素参考 V (mm³) | 绝对误差 | 相对排开体积 | 上界 |
| --- | --- | --- | --- | --- | --- |
| 0° | 700 000 | 700 000 | 0 | +0.000% | 0 |
| 5° | 700 000 | 700 625 | 625 | −0.089% | 3 805.3 |
| 10° | 700 000 | 703 750 | 3 750 | −0.533% | 15 192.2 |
| 15° | 700 000 | 706 875 | 6 875 | −0.973% | 34 074.1 |
| 20° | 700 000 | 713 750 | 13 750 | −1.926% | 60 307.4 |
| 30° | 700 000 | 730 625 | 30 625 | −4.192% | 133 974.6 |

实测最坏 `30° ⇒ 3.06%`（相对模型体积），始终在上界之内。工程含义：浮箱这类会自己找平衡的
体误差可忽略；被强制固定在 30° 的体，浮力低估约 3%。上界随 `1 - cos theta` 二次增长，
所以 `theta <= 10°` 时 ≤ 0.55%。

## 4. 阻力离散化与稳定条件

### 4.1 离散格式

阻力作用在**相对速度** `r = v - v_fluid` 上，逐轴，隐式离散：

```text
q_den  = 65536 * 1_000_000                      // Q16.16 系数 / 微秒
q_num  = k1_q16 * dt_us + k2_q16 * |r| * dt_us  // 线性项 + 二次项
r_next = r * q_den / (q_den + q_num)            // 截断整除
v_next = v_fluid + r_next
```

即 `r_next = gamma * r`，其中 `gamma = q_den / (q_den + q_num) ∈ (0, 1]`。

### 4.2 稳定条件的形式化说明

`gamma` 落在 `(0, 1]`（`q_num >= 0`，`q_den > 0`），于是三条性质对**任意系数**成立：

1. **非扩张**：`|r_next| <= |r|`。离散算子是一个收缩映射，不会给相对速度注入能量。
2. **符号保持**：`sign(r_next) == sign(r)`。阻力永远不会把体推过流体速度，因此不会反转
   相对运动方向、不会自激振荡。
3. **零系数是精确空操作**：`q_num == 0 ⟺ gamma == 1`，此时 `r_next == r` 逐位相等，
   不是「近似不变」。

因此**系数上没有稳定条件**：隐式形式对这个标量线性问题是 A 稳定的，`k1 → ∞` 时
`gamma → 0`、体平滑停到流速上，而不是发散。对照显式形式 `r_next = r - k1*dt*r - k2*dt*|r|*r`
在 `k1*dt > 2` 时立刻发散。

实测（初速 1000 m/s、流向 `(10, -456, -10)` mm/s，扫系数到 `u32::MAX`，
列「相对流速的剩余 |v|」）：

| `k1_q16` | `k2_q16` | 剩余 \|v − v_fluid\| (mm/s) |
| --- | --- | --- |
| 0 | 0 | 999 990（等于初速，精确空操作） |
| 1 | 0 | 999 989 |
| 65 536（1.0/s） | 0 | 983 596 |
| u32::MAX | 0 | 914 |
| 0 | u32::MAX | 0 |
| 1 | u32::MAX | 0 |
| u32::MAX | u32::MAX | 0 |

单调不增、从不过冲、从不变号；`k2 = u32::MAX` 时一步把相对速度压到 0（`gamma` 下溢到 0），
这就是「无穷大系数让体停在流速上」的正确极限。

### 4.3 浮力那一半是显式的，另有条件

阻力隐式、浮力则是一个显式 `dv`（与重力同形）。浮力对抗重力形成一个竖直线性弹簧：

```text
omega² = rho * area / m        // 单位 1/s²
```

位移形式稳定要求 `omega * dt < 2`（半隐式欧拉下不越过平衡点振荡发散的门槛）。
整数形式等价于

```text
gravity * dt_us² < 4 * d_eq * 1e12      // d_eq = m_g * 1e6 / (rho * area)
```

一次比较，无开方。通道把本 tick 的最坏 `omega * dt` 以 Q16.16 报在
`SdfHydroReport::max_spring_q16`，并提供 `springs_are_stable()`（`max < 2 * Q16.16`）。
**报而不拦**的原因：这是「步长 vs 吃水深度」的授权问题（作者可控），不是系数问题；
拦下来只会让一个可收敛的授权失败。实测默认场景 `max_spring_q16 = 15299`，即
`omega*dt = 0.2334 rad`，距 `2` 有一个数量级余量。

### 4.4 调用顺序契约（这一条会影响结果，必须写进 API 契约）

通道对**进入本步的速度**施加阻力，因此宿主必须：

```text
hydro.solve(world, dt_us, surface)   // 先：阻力作用于进入本步的速度
v += gravity * dt                    // 后：本步的外力冲量
position += v * dt                   // 最后：积分
```

反过来（先加重力再跑水动力）会让隐式阻力把本 tick 的重力冲量也一起衰减，离散平衡点
偏成 `b = gamma * g * dt`，吃水深度偏差 `O(k1 * dt) * d_eq`。实测 `k1 = 4/s`、
`dt = 1/60` 时偏 `3.3 mm`（吃水 50 mm，即 6.6%）。这正是半隐式欧拉的标准次序
（先阻尼后外力），也是 `prism_physics_core` 积分器自身的次序。

按该次序，离散不动点恰为 `b == g*dt`，即 `h == d_eq`：

```text
settle: final centre=0 mm draft=50 mm residual speed=-1.500 mm/s
```

`BOX_MASS_G = 500`（水的一半密度）、`BOX_HEIGHT_MM = 100` ⇒ 解析吃水
`50 mm`，实测吃水 `50 mm`、质心 `0 mm`。残速 `-1.5 mm/s` 是 `g*dt` 舍入残差量级
（`9.81/60 = 0.1635 mm/tick` 的整数化抖动），不再增长。

## 5. 预算：三维 fail-closed

| 预算 | 维度 | 检查时机 |
| --- | --- | --- |
| `max_samples` | 候选刚体数（每体一次探针） | **采样之前** |
| `max_immersed_bodies` | 实际浸没刚体数 | 采样之后、写世界之前 |
| `max_work` | `samples * 1 + immersed * 8` | 浸没数已知之后、写世界之前 |

三个维度各自对应一种真实失控：探针太多（宿主注册了整场景）、水太多（整关卡被淹）、
工作量太大（前两者都合规但组合爆炸）。`SDF_HYDRO_WORK_PER_SAMPLE = 1`、
`SDF_HYDRO_WORK_PER_BODY = 8`（深度积分 1 + 浮力轴 3 + 阻力轴 3 + 提交 1）。

**为什么「差一即拒」可实现**：求值阶段把结果写进 `scratch`，只有全部预算通过后才
`core::mem::swap(&mut self.states, &mut self.scratch)` 发布。因此被拒的 tick 里
已发布状态、`last_report`、`tick` 全部逐位不变。三个变体都带 `required` 与 `limit`：

```text
rejected with hydrodynamics would take 3 water samples, budget is 2
rejected with hydrodynamics would immerse 2 bodies, budget is 1
rejected with hydrodynamics would charge 19 work, budget is 18
```

测试 `each_budget_minus_one_rejects_before_any_write` 对每个维度分别把基线值减一，
断言 `required = 观测值`、`limit = 观测值 - 1`，并比对世界指纹、`last_report`、`states`
与 `tick + 1` 全部不变；随后重跑一遍基线 tick，报告与第一次逐字段相等。

## 6. 确定性

- 候选序由 `set_bodies` 一次性重建成规范序（体 index，再 generation），与宿主注册顺序无关。
- 每体量只从本 tick 第一遍的快照取，后面的体永远看不到前面体的写入。
- 无 HashMap、无线程、无时钟、热路径零分配（缓冲在 `new` 里 `try_reserve_exact` 一次预留完）。
- 决策路径无 `f32`：`i128` 分子/分母 + 截断整除。

实测 `two_independent_runs_are_bit_identical`：`two runs agree: centre=0 mm speed=-1.500010 mm/s`；
对比的是每 tick 的 `world` 指纹 `Vec<u64>` 全等。

## 7. 与既有接触解算的隔离

隔离不是靠「小心别写」，而是靠**没有共享对象**：

- 不持有 `SdfContactCache` 的任何引用，不调用它的方法。
- 不构造 `SdfContactKey`：本模块内 `SdfContactKey` 这个名字只出现 1 次，就在模块头
  文档里声明「从不构造它」；`SdfContactKey::canonical` 出现 0 次。不触碰
  `contacts` / `manifolds` / `solve_points` / 暖启动冲量表。
- 不吃任何接触预算（`max_contacts` / `max_contacts_per_tick` / `max_work` / TTL）。

crate 外的唯一改动是 `src/sdf.rs` 的 `mod hydrodynamics;` + `pub use`，和 `src/lib.rs`
的一组再导出——没有一行既有逻辑被修改。因此「通道关闭时既有行为逐位不变」是**结构性的**：
那部分代码路径根本没变。

两条实测证据：

```text
contact scene: 5 contacts, 5400 fingerprint words, identical with the channel wired off
5 cached contacts kept their keys and impulses across 30 hydro ticks (90 writes)
```

前者把接触场景（SDF 半空间地面 + 5 个落体球，堆叠 30 tick）跑两遍：一次完全不接水通道，
一次接上但 `enabled = false`，`(接触数, 5400 个指纹字)` 全等。后者让水通道**真的在写**
（30 tick 内 90 次速度写入），同时断言 5 条缓存接触的 `SdfContactKey` 与法向/切向/滚转
冲量逐位不变——即水动力即使生效也不进接触表。

## 8. 证据（真实运行输出）

`cargo test -p prism_world_physics_bridge --offline`
（`CARGO_TARGET_DIR=/private/tmp/prism-t-wbuoy`、`CARGO_PROFILE_DEV_DEBUG=0`、
`CARGO_INCREMENTAL=0`、`CARGO_BUILD_JOBS=3`）：

```text
23 lib + 12 sdf_broad_phase + 1 ignored sdf_broad_phase_bench + 2 sdf_broad_phase_contacts
+ 5 sdf_broad_phase_narrow_phase + 125 sdf_contact_cache + 5 sdf_ecs_schedule
+ 16 sdf_ecs_systems + 13 sdf_hydrodynamics + 18 sdf_rebake + 10 sdf_sampling
= 229 passed, 0 failed, 1 ignored；+ 1 doctest = 230
```

基线 216 + 1 doctest = 217，改后 229 + 1 = 230；既有 216 项的名字与结果一项未变。

逐项关键实测：

```text
disabled channel: writes=0 samples=0
dry at centre 0.5 m: submerged=0 mm volume=0 dv=0
dry at centre 0.05 m: submerged=0 mm volume=0 dv=0
submerged: volume=1000000 mm3 dv=327 mm/s (analytic 327.0065) -> v.y=0.327 m/s
monotone draft: (-200, 0, 0) .. (200, 100, 327)
settle: final centre=0 mm draft=50 mm residual speed=-1.500 mm/s
budget scene baseline=SdfHydroReport { registered: 3, candidates: 3, skipped: 0, sampled: 3,
  immersed: 2, fully_submerged: 1, partial: 1, dry: 1, displaced_volume_mm3: 1500000,
  buoyancy_dv_mm_s: 491, drag_dv_mm_s: [0, 0, 0], max_spring_q16: 15299, work: 19, writes: 2 }
ladder probes after two ticks: 4 levels=[2000, 3000]
two runs agree: centre=0 mm speed=-1.500010 mm/s
zero drag: pre=[1234, 0, -5678] post=[1234, 164, -5678] flow=[123, -456, 789]
```

预算场景的数字自洽：3 体（一体全浸 `V = 1e6`、一体半浸 `V = 5e5`、一体出水）
⇒ `displaced_volume_mm3 = 1_500_000`、`buoyancy_dv_mm_s = 327 + 164 = 491`、
`work = 3*1 + 2*8 = 19`、`writes = 2`（只写湿地）。

工程门禁：

- `cargo fmt -p prism_world_physics_bridge -- --check` 退出 0。
- 新模块与新测试文件 clippy 零告警（既有告警 `src/sdf.rs:524` 的 collapsible `if`、
  `prism_physics_gpu` 缺文档、`sdf_terrain_contact.rs:1252` 未用变量均为改动前既有）。
- 生产代码零 `unwrap/expect/panic!/todo!/unsafe/println!`：`hydrodynamics.rs` 内
  `unwrap(` / `expect(` / `panic!` / `todo!` / `unsafe` / `println!` 出现 0 次；唯一的
  `unwrap_or`（1 处，`hydrodynamics.rs:1254` 的 `u32::try_from(root).unwrap_or(u32::MAX)`）
  是饱和兜底，不是 panic 路径。

## 9. 八维质量评估（`docs/CODE_RULES.md` §12）

| 维度 | 现状 | 依据 |
| --- | --- | --- |
| 性能 | 满足 | 热路径零分配（缓冲 `new` 里一次性 `try_reserve_exact`）、无锁、无 panic；每 tick 每体一次探针 + 常数次整数运算；`work` 显式记账（`samples*1 + immersed*8`）可被上层帧预算直接消费。 |
| 效果 | 满足 | 完全浸没 `dv` 与解析值相对误差 `2.0e-5`；稳态吃水与解析值逐毫秒相等（50 mm）；倾斜体积误差恒在上界内（最坏 3.06% @ 30°）。 |
| 易用性 | 满足 | 三行接入：实现 `SdfHydroSurface` → `SdfHydroChannel::new(enabled_config, n)` → `set_bodies` 后每 tick `begin/solve/end`；`DISABLED` 是默认值，接错也只会什么都不做；`SdfHydroBody::new(..).with_drag(..)` 链式 builder。 |
| 易维护性 | 满足 | 单一职责（只做水动力）；模块头 200 行说明「为什么独立通道、为什么整数、为什么棱柱」；不持有其它模块对象，无散落耦合。 |
| 易拓展性 | 部分 | `SdfHydroSurface` 是 trait，分层流 / 波面只需换宿主实现，通道不用改；但**姿态/力矩**这一维没有扩展点（见 §10），要加浮力力矩必须改 `SdfHydroBodyState` 与提交阶段。 |
| 易迭代性 | 满足 | 默认关断 ⇒ 可以逐关卡灰度；配置与体描述都是 `Copy` 的纯数据，热更不改 ABI；设计文档与 version 文档同步追加。 |
| 健壮性 | 满足 | 全部 `Result`，无静默吞错；三维预算 fail-closed 且拒绝后状态逐位不变；采样密度/坐标/步长全部校验；两遍确定性有测试。 |
| 安全 | 满足 | crate 级 `#![forbid(unsafe_code)]`，本模块 0 处 `unsafe`；无 panic 路径（所有除法前校验分母，所有乘法 `checked_*`）；输入全部来自宿主但每个字段都过范围校验。 |

### 9.1 关键取舍与理由

- **偏向「效果确定」牺牲「通用形状」**：选竖直棱柱而非凸包 / 体素，因为棱柱的浸没体积是
  精确解析值、误差只有「忽略姿态」一项且可界定；代价是非棱柱体（船体、球）需要作者给
  等效 `area/height`。可接受：浮力对形状细节本来就不敏感（一阶量是排开体积），而不可界定
  的求积误差会污染确定性测试。
- **偏向「健壮性」牺牲「便利」**：三个预算都要求显式给值（`DISABLED` 全 0），没有「自动
  按体数推导」的默认。代价是接入时必须想清楚规模；收益是任何 tick 的 work 上界在构造期
  就已确定。
- **偏向「确定性与可测」牺牲「物理完备」**：不做浮力力矩 / 稳心，因此一个密度不均或
  被推歪的箱子不会自己扶正。可接受：扶正力矩需要惯性张量与浸没形状的耦合，会和
  `orientation` 通道的旋转写回打架（两边都写 `orientation` 就会双倍旋转，v0.3.0 已经踩过
  这个坑）；留作下一版独立设计。
- **偏向「不碰既有解算」牺牲「统一预算」**：水动力 work 不计入 `SdfContactCache` 的
  `max_work`。代价是上层若要「整帧 work 上限」需要自己加两个数；收益是关断时既有行为
  逐位不变，且水预算拒绝不会污染接触岛。

## 10. 未完成边界

明确不做、且**当前实现会因此在物理上失真**的项：

1. **无浮力力矩 / 稳心**：不做倾斜恢复力矩，横置的箱子不会自己扶正，只会整体上下浮动。
2. **无姿态感知**：浸没体积按竖直棱柱算，倾斜 `theta` 时按 `(1-cos theta)*H*A` 低估（§3.3 实测上界表）。
3. **单层自由液面**：液面是水平面，不支持分层（油/水）、不支持同一体脚下液面倾斜。
4. **无水面梯度**：每体只探质心一点，`area` 范围内的水位差（浪、坡降）被忽略；体越大误差越大。
5. **无波面轨道速度**：`flow_mm_s` 由宿主给，通道不推导波浪水质点速度。
6. **无压力/附加质量**：不建模附加质量、不建模入水冲击（slam）、不建模出水吸附。
7. **无流固双向耦合**：体不推水，水的流动完全由宿主决定。
8. **不与 `SdfContactCache` 统一记账**：两者 work 各自记账，上层需自行合并；也没有
   「水动力能否改变接触法向」这类交叉语义（答案是不能，水只写速度）。
9. **无 sleep 交互**：本通道不唤醒/不沉睡刚体；`resolve` 只读 `Dynamic` 体的位置速度，
   水体是否应阻止休眠由上层决定（当前实现会照常给沉睡体算并写入，可能把睡眠体拖醒由
   宿主积分器决定）。

后续迭代建议（未排期）：先做 `SdfHydroBodyState` 的浸没质心 → 浮力力矩（走 `orientation`
的旋转写回，避免双写）；再做 `area` 内 4 点探针的线性液面，把「波浪下的浮箱」误差从
O(area·∇level) 降下来。

## 11. 复现方式

```bash
cd /Users/wangkailong/Documents/GitHub/Prism
CARGO_TARGET_DIR=/private/tmp/prism-t-wbuoy CARGO_PROFILE_DEV_DEBUG=0 \
  CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=3 \
  cargo test -p prism_world_physics_bridge --offline
CARGO_TARGET_DIR=/private/tmp/prism-t-wbuoy CARGO_PROFILE_DEV_DEBUG=0 \
  CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=3 \
  cargo test -p prism_world_physics_bridge --offline --test sdf_hydrodynamics -- --nocapture
cargo fmt -p prism_world_physics_bridge -- --check
```
