# prism_world_physics_bridge 刚体关节（约束）通道设计

- 影响 crate：`prism_world_physics_bridge`（不新增依赖；不改 `prism_physics_core` / `prism_physics_gpu`）
- 代码：`src/sdf/joint.rs`（2701 行）、`src/ecs/{component,runtime,mod}.rs`（接线）
- 证据：`text/unit/sdf_joints.rs`（11 项，796 行）、`text/unit/sdf_ecs_joints.rs`（5 项，277 行）
- 里程碑：物理从「自由刚体 + 接触」扩到「受约束刚体」

## 0. 目标与不变量

到这个切片之前，bridge 里的刚体只有两种命运：被接触推开，或者自由落体。关卡里最普通的
机械结构——门轴、活塞、挂链——一个都表达不了。本设计补上关节通道，同时守住五条不变量：

1. **几何与限位全整数**：锚点以微米、限位以毫度/微米进入，位置误差以纳米计量，姿态基
   是 `SdfFixedBasis` 的 Q16.16。判定路径上没有 `f32`。
2. **接触与关节互不侵占**：关节在 `SdfContactSolver` 里是**并行通道**，不进接触流形、不
   占接触槽位、不吃接触预算。`text/unit/sdf_joints.rs` 实测 `contact work 18 -> 18`，
   同时 `joint work 204`。
3. **在既有迭代循环里逐轮生效**：关节速度行插在每次 `velocity_sweep` 之后，位置投影插在
   每次 `position_pass` 之后，与接触交替 Gauss-Seidel，而不是「先解完接触再解关节」。
4. **预算 fail-closed**：工作预算在**任何状态变更之前**检查，差一即拒，拒绝后世界逐位不变。
5. **确定性**：键是全序的 `SdfJointKey`（body 对按 `(index, generation)` 规范化 + slot），
   驻留集合是排序 `Vec`，无 `HashMap` 迭代、无时钟、无随机。同场景两遍逐位相同。

## 1. 为什么是并行通道，而不是接触流形里的一个特例

关节行和接触行形状相似（都是「世界方向 + 力臂 + 有效质量」），但语义相反：

| | 接触行 | 关节行 |
|---|---|---|
| 单/双边 | 单边（冲量 ≥ 0，只能推） | 双边（可拉可压）；限位行单边 |
| 存在性 | 每 tick 重新生成，可能消失 | 作者注册即持续存在，除非显式注销 |
| 位置修正 | 沿法线分离穿透 | 把两个锚点拉回同一点 / 把相对转角压回限位内 |
| 预算 | 接触数、流形修正、接触工作 | 关节数、行数、关节工作 |

把关节混进流形会立刻污染三件事：接触容量被机械结构吃掉、关节的生命周期被「每 tick 重新
生成」的语义撕碎、接触的 `work` 里混进关节计数从而让既有基准失去可比性。所以它是独立的
`SdfJointChannel`，自带生命周期与预算，只在 `SdfContactCache::solve` 的四个人为插入点上
与接触交替。

## 2. 数据模型

### 2.1 单位域

| 量 | 类型 | 单位 | 说明 |
|---|---|---|---|
| 锚点 | `SdfJointAnchor` | 微米（i64） | 公开构造接受毫米（i32），内部一律微米 |
| 线性限位 | `SdfLinearLimit` | 微米（i64） | 行程 `[min, max]` |
| 角限位 | `SdfAngularLimit` | 毫度（i32） | `[-180000, 180000]` |
| 位置误差 | `i64` | 纳米 | 锚点分离向量的分量 |
| 姿态基 | `SdfFixedBasis` | Q16.16 | 复用 `sdf::oriented_shape`，`SDF_JOINT_Q16_ONE = 65536` |
| 相对转角 | `i64` | Q16.16 弧度 | `sinθ/2` 形式的分量 + 余弦 |

锚点用**微米**而不是毫米是有意的：毫米是作者单位，微米是 `f32` 在 ±1 km 尺度上还能精确
表示「1 mm 的千分之一」的量级。毫米量化会让一个 50 mm 的连杆在 1000 次投影后累积可见
误差；微米量化把这项误差压到 slop 以下（§6 实测 999 nm）。

`SdfJointAnchor::nanometres()` 把微米乘 1000 得到纳米世界坐标，全程 `i64`（上限
`SDF_JOINT_MAX_ABS_COORD_NM = 1e15`，约 1000 km，超出即 `InvalidAnchor`）。

### 2.2 三种关节与它们的行

轴一律是**刚体 A 的局部轴**（`0..=2`），因为作者关心的是「这扇门绕它自己的铰链轴转」。

| 关节 | 保留自由度 | 行数 | 行构成 |
|---|---|---|---|
| `Fixed` | 无 | 6 | 3 条世界轴线性行（锁锚点）+ 3 条世界轴角行（锁姿态） |
| `Hinge { axis, limit }` | 绕 `axis` 转动 | 5（+1） | 3 条世界轴线性行 + 2 条 basis 列的角行（锁住两个非自由轴）+ 可选 1 条角限位行 |
| `Slider { axis, limit }` | 沿 `axis` 平动 | 5（+1） | 2 条 basis 列的线性行（锁住两个非轴方向）+ 3 条世界轴角行 + 可选 1 条线限位行 |

`row_count()` 把「+1 限位行」算进去，所以预算与报告里的行数就是实际求值的行数，不会少算。

固定关节的 3 条线性行取**世界轴**而不是 A 的 basis 列：锁死一个点时，世界轴是标准正交
基，条件数最好；铰链/滑轨的非自由方向必须跟着 A 转，所以那两处用 basis 列。

### 2.3 键与驻留

```rust
SdfJointKey { body_a: BodyHandle, body_b: BodyHandle, slot: u32 }
```

构造时按 `(index, generation)` 规范化两端，保证 `(A,B)` 与 `(B,A)` 是同一个键。`slot` 区分
同一对刚体上的多个关节（一根轴上的两个铰链、一个固定 + 一个滑轨）。`BodyHandle` 没有
`Ord`，所以键的 `Ord` 是手写的 `body_order()` 元组比较。

**Entity 永远不是键。** ECS 侧 `SdfJoint` 组件持有 `Entity`，但 `SdfPhysicsRuntime::collect_joints`
会在每 tick 把它映射成按内容排序后的 `BodyHandle` rank，再构造键。同一个场景即使实体注册
顺序不同，rank 相同 → 键相同 → 求解算术逐位相同（`text/unit/sdf_ecs_joints.rs` 的
`two_replays_of_a_joint_scene_are_bit_identical` 断言）。

驻留语义：`set_joints(&[SdfJoint])` 是**全量声明**——本次没有出现的旧条目不会立刻消失，而是
标 `matched = false` 并保留冲量，`end_tick()` 里按 `ttl_ticks` 老化淘汰。授权一次后关节持续
生效，宿主不需要每 tick 重发，而 `ttl` 让「删掉组件」在有限 tick 内收敛。

## 3. 行求解

### 3.1 速度行

每行在每轮开始时按**当前位姿**重建几何（`JointPose::read` 读 `mass_properties` / `position` /
`orientation`），然后：

```
current   = 该行方向上的相对速度（含角向）
bias      = 位置误差 * bias_q16 / dt   （线性：nm/s；角向：Q16.16/s）
target    = bias                       （双边行）
applied   = effective_mass * (target - current)
accum     += applied
apply_impulse / apply_torque_impulse
```

有效质量复用接触通道的公式，不另写一套：

- 线性行 `1 / (inv_m_a + inv_m_b + n·((I_a⁻¹(r_a×n))×r_a) + n·((I_b⁻¹(r_b×n))×r_b))`
- 角行 `1 / (n·((I_a⁻¹ + I_b⁻¹) n))`

累加量存成**世界向量**（`linear_impulse: Vec3`、`angular_impulse: Vec3`），而不是每行的标量：
行的方向随位姿变化，标量累加在方向旋转后会指向错误的世界方向。热启动时直接重放这两个
向量，语义与接触通道一致。

### 3.2 限位行（本设计最容易写错的地方）

第一版把限位行写成 `target = violation / dt`——「用接近速度把超限部分推回去」。这在单 tick
里看着对，实际上是**每 tick 注入一次能量**：位置投影已经把关节推回边界，下一 tick 限位行
又从速度里读到超限、再推一次，两次叠加让速度序列变成
`-0.1 → -2.2 → -4.3 → 6.05 → -7.7 → 12 → -26 → 21 m/s`，滑轨在 12 tick 里飞出 5.7e14 nm。
铰链同样冲到 5.84 rad 的「穿越」。

修好后的规则只有一条：**限位行只负责让逼近速度为 0（弹性恢复系数另加）**。

```
target = -restitution_q16 * current      // restitution 默认 0 → 停住
applied = max(0, accum + effective_mass * (target - current)) - accum
```

三条附带规则，缺一条就退化：

1. **参与带宽带 slop**：位置投影停在恰好边界上，边界点若判定「未接触」，下一 tick 关节就
   交还给积分器，于是抖动。所以 `above >= -angular_slop` 就算触限（滑轨同理用
   `travel >= max - slop`）。
2. **限位冲量不进双边累加器**：第一版把限位冲量加进 `linear_impulse`，热启动时当双边冲量
   重放，把停住的关节弹射出去。现在 `limit_impulse` 单独存，热启动时按 `limit_side` 用
   `limit_direction()` 求方向后重放。
3. **边翻转清零**：`limit_side` 从 +1 变 -1 时清空 `limit_impulse`，否则上一边界的累积会
   顶住新边界。

### 3.3 位置投影

每轮 `position_pass` 之后跑一次，把剩余误差按逆质量/逆惯量比分摊：

```
step_a = -error * s_a / (s_a + s_b)      // s = inv_mass 或 tr(I⁻¹)
step_b = +error * s_b / (s_a + s_b)
set_position(a, pos_a + step_a)
turn_body(a, rotated(orientation_a, raw_rotation))
```

三点实现细节，都是踩过的坑：

- **组合后一次施加**：线性 + 角 + 限位三段修正先累加到 `step_a_nm` / `turn_a`，最后各调一次
  `set_position` / `turn_body`。第一版让限位投影用同一份**旧**位置作基座再 `set_position`
  一次，把线性修正整个冲掉——于是固定关节稳态漂移 171282 nm。
- **满量偏置**：`position_bias_q16` 默认 `Q16_ONE`。若用半量（`0.5`），4 轮后残留
  `0.5^4 = 6.25%`，长链会以每 tick 几纳米的速率持续蠕变。
- **滑轨先扣自由轴分量**：`project_linear` 在滑轨上把沿自由轴的误差分量减掉再分摊，否则
  「允许移动的方向」会被当成误差修正掉。

## 4. 生命周期与失败语义

```text
set_joints(&[..])   全量校验（重复键 / 容量 / 轴 / 限位）→ 全过后才替换
begin_solve(world, dt, velocity_iterations, position_rounds)   // 只读校验 + 预算
warm_start(world)   重放缓存冲量，唤醒两端
step_velocity(world, dt_ns) -> f32     // 每次 velocity_sweep 之后
step_position(world) -> bool           // 每次 position_pass 之后
end_tick() -> usize                    // TTL 老化，返回淘汰数
```

`SdfJointChannel` 也提供 `solve(world, dt)` 单 tick 入口，供不跑接触的宿主与测试使用。

fail-closed 的三层：

1. **注册期**：`set_joints` 先写私有 `scratch` 缓冲查重校验，全部通过后才 `staged.clear()`
   + `extend_from_slice`。被拒的调用不改任何已发布状态（第一版在查重前就写入，一次失败的
   注册会污染驻留集合，`channel.joints().len()` 从 1 变 2）。
2. **求解前**：`planned_work = 关节数*4 + 行数*2*扫数 + 行数*1*轮数` 超过 `max_work` 即
   `WorkBudgetExceeded{required, limit}`，此时一次冲量都没施加。
3. **运行期**：`apply_impulse` 返回 `false` / 位姿非有限 → `SolverImpulseRejected` /
   `InvalidBodyState`，世界保持上一次成功求解的位姿。

预算独立：关节的 `work` 与 `planned_work` 是 `SdfJointSolveReport` 自己的字段，接触的
`work` 完全不知道关节存在。`SdfContactSolveReport` 只是把 `joints: SdfJointSolveReport`
整个嵌进去。

## 5. ECS 接线

- 组件 `ecs::SdfJoint { first, second, slot, kind, anchor_a, anchor_b }`（实体空间，作者写）。
- `SdfPhysicsRuntime::collect_joints` 在每次 `step_substep` 的 `sync_mirror` 之后、`generate`
  之前执行：查询组件 → 按 `(first, second, slot)` 排序 → 用本 tick 的 `(entity → rank handle)`
  表映射 → `SdfJointKey::new` 规范化 → `cache.set_joints(&self.joints)`。
- 端点没被提取成刚体 → `SdfPhysicsFailure::JointBodyMissing { entity }`，tick 失败且不写回。
  静默跳过一条约束会让两个刚体悄悄分开，这是最坏的失败模式。
- `SdfPhysicsTickReport.joints` 报本次注册数，`SdfPhysicsCapacities.joints` 报缓冲容量。
- 名称分层：根导出的 `SdfJoint` 是求解器的 handle 空间描述符，`ecs::SdfJoint` 是实体空间
  的作者记录。两者刻意不同名空间，编译器替我们守住这条线。

## 6. 验证数据（`cargo test -p prism_world_physics_bridge --offline`）

| 证据 | 断言 | 实测 |
|---|---|---|
| 固定关节长期漂移 | 900 tick 后锚点分离 ≤ slop | **999 nm**（slop 1000 nm） |
| 铰链限位 | 最大角 ≤ 45°，不穿越 | **0.7854 rad = 45.000°** |
| 滑轨单轴 | 只在自由轴移动 | 行程 **20 000 000 nm = 20.0 mm**，离轴 **1000 nm** |
| 接触隔离 | 有/无关节的接触 work 相同 | `contact work 18 -> 18`，`joint work 204` |
| 确定性 | 两遍世界与报告逐位相同 | 通过 |
| 预算 | 恰好通过；减一被拒且状态位级不变 | 通过 |
| 热启动 | 第二 tick 净冲量远小于冷启动 | **3.0e-5 vs 0.327**（≈1.09e4×） |
| ECS 固定关节 | 60 tick 悬挂漂移 | **9.83e-7 m** |
| ECS 失败路径 | 端点非刚体 → tick 失败且零写回 | 通过 |

关于热启动的**诚实结论**：它让第二 tick 需要施加的净冲量从 0.327 掉到 3.0e-5，但**不改善
精度**——每条行都是无 clamp 的双边行且有效质量精确，单次 sweep 就落在解上，缓存没有残余可
携带。3 节固定链在 `velocity_iterations = 1` 下 warm / cold 的最坏漂移都是 26 362 506 nm，
逐纳米相同。所以本设计不宣称「热启动提升收敛」，只宣称它是**精确保持的状态载体**：限位累加
器与键身份必须跨 tick 存活，否则停住的关节每 tick 从头累积。

## 7. 已知边界

- 冲量响应层仍是 `f32`（`prism_physics_core` 的 `MassProperties` / 速度表示决定），整数域覆盖
  锚点、限位、误差测量与全部判定。强行 `i128` 求逆质量矩阵会把出错率推高一个量级而不改善
  可观测行为。
- 不支持球关节（3 自由度）、平面关节、齿轮/皮带耦合、马达驱动。
- 关节不参与休眠岛判定：关节两端被 `warm_start` 无条件唤醒（运动学链接不允许单边入睡），
  所以一条悬挂链永远不会整体休眠。这是保守选择，代价是 CPU 而非正确性。
- 一帧内的关节集合不缓存，每子步重新查询组件（`QueryState` 缓存了原型匹配表，所以成本是
  一次遍历）。
- ECS 侧未暴露关节预算配置入口；超出 `SdfJointLimits::default()`（512 条）会 fail-closed
  报 `CapacityExceeded`，宿主需要 `cache.set_joint_limits()` 自行放大。

## 8. 多维质量评估（`docs/CODE_RULES.md` §12 八维）

| 维度 | 现状 | 依据 / 取舍 |
|---|---|---|
| 性能 | 部分满足 | 求解期零分配：所有缓冲在 `SdfJointChannel::new` 预留，`solve` 只写已分配槽位。每 tick 每关节 5–6 行 × 8 扫 × 4 轮 = 最多 192 次行求值；工作预算把它卡在 262 144 以内，实测 204。未做基准：关节通道尚未进入任何性能路径的验收线，记为 PLANNED。 |
| 效果 | 满足 | 固定关节 900 tick 漂移 999 nm（slop 内）、铰链不穿越 45°、滑轨离轴 1000 nm、ECS 悬挂 9.83e-7 m。三条关键不变量都有独立量测（测试侧自己用 `SdfFixedBasis` + `i128` 重算锚点，不复用生产代码）。 |
| 易用性 | 满足 | 三个构造器 `fixed` / `hinge` / `slider` + `SdfJointAnchor::from_millimetres` 让作者用毫米与度书写；默认 `DEFAULT` 配置开箱可用；`SdfJoint::new` 让「kind 作为数据」的宿主（ECS）也能走同一套校验。 |
| 易维护性 | 部分满足 | 单文件 2701 行偏大，但按「单位 / 类型 / 行求解 / 投影 / 通道」分段，且与同 crate 的 `hydrodynamics.rs`（1328 行）同风格。已知未拆：行求解与投影共享 `JointGeometry`，可再抽一层。 |
| 易拓展性 | 满足 | 加一种关节 = 加一个 `SdfJointKind` 变体 + `row_count()` 一个分支 + 行生成一个 match 臂，求解循环与预算不需要改。球关节与平面关节都落在这个形状里。 |
| 易迭代性 | 满足 | 配置是 builder 链且 `validate()` 统一把关；`position_bias_q16` / `restitution_q16` 这类行为开关都能在不改结构体的前提下调整。 |
| 健壮性 | 满足 | 17 个错误变体独立成 `SdfJointError`，注册期 / 求解前 / 运行期三层 fail-closed；拒绝时零改动（`set_joints` 的 scratch 暂存、预算先于施加、世界变更前校验）。 |
| 安全 | 满足 | `#![forbid(unsafe_code)]` 生效；无 `unsafe`、无 `unwrap`/`expect`/`panic!`/`todo!`/`println!`（生产代码）；`i128` 中间量 + 显式 `ArithmeticOverflow`。 |

### 8.1 取舍记录

1. **偏向「正确性 + 确定性」，牺牲「全整数求解」**。任务要求全整数，但 crate 的求解器与
   `PhysicsWorld` 冲量接口是 `f32`。选择把整数域划在锚点/限位/判定/误差测量，冲量响应沿用
   `f32`，并在模块文档与本文显式声明边界——而不是造一条与既有求解器平行的 `i128` 求解路径
   （那会让两套物理在同一个世界里互相矛盾）。
2. **偏向「停住」而非「弹性」**。限位默认 `restitution = 0`：铰链撞限位就停，不反弹。这符合
   关卡机械的手感预期，也让「不穿越」成为可断言的性质；需要弹性的宿主显式 `with_restitution`。
3. **偏向「满量投影」而非「温和修正」**。`position_bias_q16 = ONE` 每轮把误差压到 slop，
   代价是视觉上可能比「软约束」生硬。实测半量偏置会让长链持续蠕变，所以默认取满量。
4. **牺牲关节休眠**。关节两端强制唤醒，一条悬挂链永不休眠。保守但正确：让一端睡眠会让关节
   在无冲量更新下慢慢漂移。

### 8.2 已知未覆盖项

- 无基准（`benches/` 里没有关节用例），性能维度只有工作计数而非微秒。PLANNED。
- 无马达/弹簧驱动、无球/平面关节、无关节断裂阈值。
- `SdfJointChannel::footprint_bytes` 不计入 `SdfContactCache::footprint_bytes`（缓存自己
  独立预算），宿主若同时开了大接触表与大关节表，两块内存相加可能超出预期。
