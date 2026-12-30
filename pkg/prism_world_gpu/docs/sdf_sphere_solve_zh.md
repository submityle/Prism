# SDF 球批接触求解 GPU 核（ABI v1）

## 状态

`SdfContactCache` 的 SDF 球批路径里，`generate` 产出接触之后到 `solve` 收敛之间
有一段纯算术的热循环：每轮位置修正之间的法向冲量扫描、两个切向的库仑摩擦、以及
位置修正后必须重算的力臂。它的计算量是 `contacts × iterations`，而在球批场景
（上千个球压在同一块地形上）里这个乘积就是整帧物理的主要成本。

本模块把这一段搬上 GPU：`sdf_sphere_solve` 用一条 WGSL compute kernel 跑完整一轮
求解，输入输出是**纯整数/定点**的紧凑 ABI，可动体与不可动体的角色、切线基、有效
质量、恢复目标、暖启动冲量全部由 host 预先算好并按 `i32` 打包；kernel 内没有
`f32`/`f64` 值，因此没有厂商浮点自由度（FMA 合并、denormal 冲刷、超越函数 ULP）
可以进入结果。

已实现：ABI v1 定义、定点求解核（法向 + 库仑摩擦 + Baumgarte 位置修正 + 力臂重算）、
host 侧打包与失败关闭校验、四项预算、显式 CPU 回退路由与计数、仓内 12 个单元测试、
Apple M2 实卡 5 个集成测试（含三 fixture 读回与两次 dispatch 逐字节比对）。

未实现（见「未完成边界」）：滚动阻力通道、sleep 过滤、暖启动缩放、核内收敛早退
归约、以及接入引擎真实 tick 的调用点替换。

## 为什么「一接触一线程」是精确的，不是近似

CPU 的 `solve` 是顺序 Gauss-Seidel：按 `build_order()` 排好序，一个接触一个接触地
施加冲量，后一个接触看得到前一个接触造成的速度变化。要逐位复现它，直觉上必须
串行——除非接触之间根本不共享可动体。

在这条路径上它们确实不共享：

1. `manifold_from_gradient`（`pkg/prism_world_physics_bridge/src/sdf/contact_cache.rs`）
   对每个球只 `push` 一个 `ContactPoint`，所以一个球面流形只有一个接触点；
2. `SdfSphereBatchLimits` 要求批内球体 handle 唯一，所以任何两个接触的唯一公共
   刚体是不可动的世界刚体；
3. 不可动刚体 `inv_mass == 0 && inv_inertia == ZERO`，`apply_solve_impulse` 对它
   不施加冲量（`is_movable` 为假直接跳过），它的速度恒为零。

于是 CPU 的顺序扫描与「每个接触在自己的线程里按自己的法向→切向顺序扫描」访问的是
**同一串算术、同一顺序**，只是线程之间不互相观察。接触因此按构造相互独立。

这个前提由 host 显式强制：`check_contact_independence` 遍历所有接触的可动体
`(index, generation)`，同一个可动体出现在两个接触里就报 `SharedMovableBody`，
在打包与任何 GPU 资源创建之前失败关闭。不可动刚体被多个接触共享是正常的、允许的。

## ABI

三块缓冲，全部 `vec4<i32>` 行，无填充、无对齐空洞。

### 输入记录：320 字节 / 20 行，第 N 行在第 `20 * id + N` 个字

| 行 | 内容 | 含义 |
| --- | --- | --- |
| 0 | `handles` | `(a.index, a.generation, b.index, b.generation)`，整数不量化 |
| 1 | `normal` | 接触法向，由 a 指向 b |
| 2 | `basis0` | 切线基 0 |
| 3 | `basis1` | 切线基 1（`normal × basis0`） |
| 4 | `r_a` | `point_a - position_a` |
| 5 | `r_b` | `point_b - position_b` |
| 6 | `linear_a` | a 的线速度 |
| 7 | `angular_a` | a 的角速度 |
| 8 | `linear_b` | b 的线速度 |
| 9 | `angular_b` | b 的角速度 |
| 10 | `inertia_a` 行 0 | `(I00, I01, I02, inv_mass_a)` |
| 11–12 | `inertia_a` 行 1–2 | 世界系逆惯量 |
| 13 | `inertia_b` 行 0 | `(J00, J01, J02, inv_mass_b)` |
| 14–15 | `inertia_b` 行 1–2 | 世界系逆惯量 |
| 16 | `mass` | `(mass_normal, mass_tangent0, mass_tangent1, restitution_target)` |
| 17 | `surface` | `(penetration, static_friction, dynamic_friction, 0)` |
| 18 | `warm` | `(warm_normal, warm_t0, warm_t1, 0)` |
| 19 | 保留 | 必须为 0 |

### 输出记录：144 字节 / 9 行，第 N 行在第 `9 * id + N` 个字

| 行 | 内容 |
| --- | --- |
| 0 | `handles`，原样回显输入行 0（用于核对线程与记录的对应关系） |
| 1 | `(normal_impulse, tangent_0, tangent_1, max_impulse_delta)` |
| 2–3 | 各轮位置修正量，`rounds 0..3` 与 `4..7`，未动的轮为 0 |
| 4–7 | `linear_a`、`angular_a`、`linear_b`、`angular_b`（求解后的最终速度） |
| 8 | `(velocity sweeps 实跑数, position rounds 实跑数, 是否暖启动, 0)` |

### uniform：32 字节 / 2 行

| 行 | 内容 |
| --- | --- |
| 0 | `(baumgarte, penetration_slop, position_budget, max_iterations)` |
| 1 | `(velocity_iterations, position_rounds, contact_count, 0)` |

`position_budget = max_correction_speed_m_s * dt`，与 CPU 的
`position_pass` 用的是同一个量。

### 定点格式

所有物理量是 `i32` 里的 Q16.16：分辨率 `2^-16 = 1.52587890625e-5`，范围约 ±32767.999。
打包规则在 host 侧统一：

- 乘 `65536` 后四舍五入（远离零）；
- `|value| * 65536 >= 2147483647` 报 `FieldOutOfRange`（带接触下标与字段名），
  不静默饱和；
- 非有限值报 `NonFiniteField`；
- 逆质量/质量/穿透深度/摩擦系数/恢复系数为负报 `NegativeQuantity`；
- 法向与切线基离正交归一超过 `1e-3` 报 `DegenerateBasis`（基退化会让定点除法放大误差）。

kernel 内的乘法是 `mul_q16`（16 位分肢拆成 64 位中间量，再取高 32 位并半远离零舍入），
除法是 `div_q16`（把被除数左移 16 位后做 48 步恢复式长除法，截断），加減饱和在
`±2147483647`。饱和只是越界时的安全网：所有进入 kernel 的字段都已被 host 校验在
文档范围内，域内不会触发。

## 求解顺序（与 CPU 逐步对应）

`for round in 0..position_rounds`：

1. 只在 `round == 0` 且暖启动冲量非零时施加一次暖启动冲量
   （对应 `build_solve_point` 里 `warm_normal`/`warm_tangent` 的投影结果）；
2. `for _ in 0..velocity_iterations`（累计到 `max_iterations` 为止）：
   - 法向：`lambda = -mass_normal * (v_n - restitution_target)`，
     `updated = max(previous + lambda, 0)`，`delta = updated - previous`，
     `delta != 0` 才施加；
   - 摩擦：`candidate[i] = t[i] - mass_tangent[i] * v_t[i]`，
     `|candidate| <= static_friction * normal_impulse` 取候选，否则按
     `dynamic_friction * normal_impulse / |candidate|` 缩放到动摩擦锥；
3. Baumgarte 位置修正：
   `residual = max(penetration - applied, 0)`、
   `depth = max(residual - slop, 0)`、
   `remaining = max(budget - applied, 0)`、
   `correction = min(baumgarte * depth, remaining)`，
   `total = inv_mass_a + inv_mass_b`，动的一侧位移 `correction * inv_mass / total`；
4. **力臂重算**：位置一变，`r = point - position` 就变。CPU 的 `apply_impulse`
   每次都从**当前位置**重算力臂，所以 kernel 在同一轮里把
   `r_a += normal * moved_a`、`r_b -= normal * moved_b`，让下一轮法向/摩擦通道用到的
   力臂与 CPU 看到的一致。

`mass_normal`、`mass_tangent`、切线基只在 host 侧由**初始**力臂算一次，之后不重算
——CPU 的 `build_solve_point` 也是这样，位置修正不回灌这些常量。

## 与 CPU 的差异：上界与实测

### 可等价（有据）

- **累加顺序**：不存在差异。接触按构造成对独立（见上），CPU 的 Gauss-Seidel 与
  kernel 的逐接触扫描是同一串算术。
- **`build_order` 的 Depth 排序**：不改变结果。排序只影响 Gauss-Seidel 的访问顺序，
  而访问顺序在独立接触下不可观测。
- **暖启动**：host 侧按 CPU 的同一公式投影好再打包，kernel 只施加。

### 无法逐位等价，附可验证容差

| 项 | 差异来源 | 可验证上界 |
| --- | --- | --- |
| 冲量/速度字段的量化 | Q16.16 表示误差，`mass_normal` 等派生量在 host 侧就被量化 | 冲量 `8·sweeps·unit`，线速度 `16·sweeps·unit`，角速度 `32·sweeps·unit` |
| 位置修正累计 | 每轮修正量与累计和都量化 | `4·rounds·unit` |
| `convergence_impulse_tolerance > 0` 的早退 | 核不做全局归约（会引入跨线程耦合），因此跑满预算 | CPU 早退时 `max_impulse_delta <= tol`，剩余 `S_rem` 轮的 `\|ΔJ\| <= S_rem·tol`；对应 `\|Δv\| <= S_rem·tol·(inv_mass_a + inv_mass_b + 角项)` |
| 摩擦的静/动分支 | 离散分支；候选模长落在静摩擦极限 `±unit` 内时可能换支 | 锥不变式 `\|t\| <= mu_s·J + 8·unit`，且 `J >= 0` |
| 力臂重算的浮点路径 | CPU 从 f32 位置重算 `r = point - position`（两次舍入），核用增量 `r += n·c·inv/total` | 实测已在速度上界内（见下）；数学上同一增量，差异是 f32 舍入而非公式 |
| 滚动阻力、sleep、暖启动缩放因子 | 核不实现 | 见「未完成边界」，调用方需保证 `SdfRollingConfig::DISABLED`、已滤掉 sleeping 体、`warm_start = 1.0` |

`unit = 2^-16`，`sweeps = velocity_iterations · position_rounds`。默认配置
（4 × 3 = 12 sweeps、3 rounds）下：冲量界 `1.465e-3`、线速度界 `2.930e-3`、
角速度界 `5.860e-3`、修正界 `1.831e-4`。

### 实测（Apple M2 / Metal，`AdapterEvidence { backend: "Metal", device_type: "IntegratedGpu" }`）

外部对照程序把**真实** `SdfContactCache::solve`（`convergence_impulse_tolerance = 0`、
`warm_start = 1.0`、rolling 关闭）与 GPU 读回放在同一份物理输入上比较。它必须在仓外：
本 crate 不能依赖 `prism_world_physics_bridge`（新增 dev-dependency 会改写 `Cargo.lock`，
而 `Cargo.lock` 不在写集内）。

| fixture | CPU ↔ f32 孪生 `\|Δv\|` | CPU ↔ f32 孪生 `\|Δω\|` | CPU ↔ GPU `\|Δv\|` | CPU ↔ GPU `\|Δω\|` | 总法向冲量 CPU / GPU |
| --- | --- | --- | --- | --- | --- |
| 静止球压地（穿透 2 mm） | 0 | 0 | 0 | 0 | 0 / 0 |
| 两球对撞（穿透 1 cm，2 m/s 接近） | 0 | 0 | `1.019e-5` | 0 | 1.333333 / 1.333328 |
| 斜坡滑动（质点，μs 0.6 / μd 0.4） | `4.938e-8` | 0 | `2.469e-8` | 0 | 1.000000 / 1.000000 |
| 斜坡偏心带惯量（角速度被激励） | `2.896e-5` | `1.649e-6` | `3.759e-5` | `1.348e-5` | 0.988803 / 0.988800 |

最差：CPU ↔ GPU 线速度 `3.759e-5`（界 `2.930e-3`，余量 78×）、角速度 `1.348e-5`
（界 `5.860e-3`，余量 435×）、冲量 `5.126e-6`（界 `1.465e-3`，余量 286×）、
单轮修正 `7.412e-6`（界 `1.831e-4`，余量 25×）。仓内集成测试在三个 fixture 上
独立复现了同一量级（`7.412e-6` / `1.019e-5` / `7.391e-6`）。

### 原因分解（按贡献排序）

1. **`mass_normal` 的量化**占主导。两球 fixture 的真值是 `1/(0.5+1) = 2/3`，
   打包成 `43691/65536 = 0.6666718`（相对误差 `7.6e-6`），冲量随之偏
   `1.0e-5` 量级，正好等于实测的速度差。质心受力 `Δv = ΔJ · inv_mass`。
2. **每次 sweep 的冲量再量化**：更新后的冲量落回 Q16.16，每次最多半个单位；
   收敛后 `delta == 0` 不再累加，所以实测远小于 `8·sweeps·unit` 的保守界。
3. **位置修正与力臂重算的舍入路径**：这是 CPU ↔ f32 孪生在偏心 fixture 上
   出现 `2.9e-5` / `1.6e-6` 的唯一来源（其余三项为 0 或 ULP 级）。它不是公式差异，
   而是「从 f32 位置重算力臂」与「增量更新力臂」的舍入不同。
4. **不存在累加顺序项**（接触独立）。
5. **静/动摩擦分支**在四个 fixture 上都没有翻转（`ramp` 的候选模长 2.0 远高于
   静摩擦极限 0.6，`ramp_spin` 落在动摩擦支内），但它是唯一可能产生跳变的地方，
   因此用锥不变式而不是仅靠容差兜住。

## 确定性

结构上：一个线程只读自己那份 320 字节输入与 32 字节 uniform，只写自己那份 144 字节
输出；没有 workgroup 共享内存、没有 `workgroupBarrier`、没有原子、不读别的线程的
输出。工作到线程的映射是全函数，所以结果不可能依赖 workgroup 划分或 dispatch 顺序。

实测两层证据：

1. **两次 dispatch 逐字节相同**：仓内每个集成测试都通过 `dispatch_twice` 走两遍
   完整 `dispatch → 读回`，断言两段字节完全相等。
2. **工作组分划无关**：接触数取 1、63、64、65、127、129（跨过 64 的每个边界），
   逐字节比对读回结果；只有第 0 行的 handle 回显随数量变化，其余完全一致。
3. **与整数孪生逐位相同**：读回字节必须等于 `text/reference` 里整数孪生
   `solve_fixed` 的输出，一字不差。这说明定点路径不是「近似」，而是可复现的。

naga 门禁（单元测试）额外断言：恰好 1 个入口、`@workgroup_size(64)` 与常量一致、
3 个 group 0 绑定（uniform / 只读 storage / 读存储）、**0 个浮点标量、0 个原子**。

## 四项 fail-closed 预算

顺序是固定的，并且全部早于任何 wgpu 资源创建与写回：

| 顺位 | 项 | 字段 | 判据 |
| --- | --- | --- | --- |
| 1 | 球数 | `max_spheres` | `spheres > max_spheres` 报 `SphereBudgetExceeded` |
| 2 | 接触数 | `max_contacts` | `contacts > max_contacts` 报 `ContactBudgetExceeded` |
| 3 | 分派线程数 | `max_dispatch_threads` | `ceil(contacts/64)·64 > 上限` 报 `DispatchThreadsExceeded` |
| 4 | 缓冲区字节 | `max_buffer_bytes` | `contacts·320 + 2·contacts·144 + 32 > 上限` 报 `BufferBudgetExceeded` |

第 4 项里 `2·contacts·144` 是输出缓冲加一份 `MAP_READ` 暂存缓冲。全部乘法用
`checked_mul`/`checked_add`，溢出报 `ArithmeticOverflow`。`GpuSdfSphereSolve::new`
在第一次 `create_buffer` 之前再核算一遍自有字节，并拒绝 `capacity == 0` 与
`capacity > max_contacts`。

## 回退路径

`solve_routed` 是唯一入口，返回 `SdfSphereSolveOutcome`：

| 情形 | 结果 | 计数 |
| --- | --- | --- |
| `context == None` | `CpuFallback { NoAdapter }` | `cpu_fallbacks += 1` |
| 适配器 `!evidence().is_hardware()` | `CpuFallback { SoftwareAdapter }` | `cpu_fallbacks += 1` |
| dispatch / 读回 / 映射失败 | `CpuFallback { DeviceFault { stage } }` | `cpu_fallbacks += 1` |
| 正常 | `Gpu { results }` | `gpu_solves += 1` |
| 预算/配置/打包/坏输入 | 硬错误，**不回退** | 不变 |

顺序是 load-bearing 的：`budget.admit` → `config.validate` → `encode_contacts`
（校验并打包）→ 才做路由选择。也就是说坏输入在两条路径上都会被拒绝，不会因为
「没有 GPU」就悄悄放过。回退永远是被计数的显式结果，绝不返回可能错误的数据；
引擎既有的 CPU `solve` 就是这个回退的执行者。

## 证据

- `pkg/prism_world_gpu/text/unit/sdf_sphere_solve.rs`：12 个单元测试——kernel 的
  naga 校验与「零浮点/零原子」断言、打包体尺寸与 kernel 行表一致、量化取整、
  非有限值/越界/退化基/负量的失败关闭、结果解码是纯字节搬运、四项预算逐项越界、
  共享可动体被拒、回退计数与「调用方错误不算回退」、非法配置早于路由被拒、
  容差推导覆盖每个字段并随 sweep 增长。
- `pkg/prism_world_gpu/text/integration/sdf_sphere_solve_gpu.rs`：5 个实卡测试——
  静止球、两球穿透（解析冲量 `J = 4/3`）、斜坡滑动（解析 `J = 1.0`、`μd·J = 0.4`、
  锥不变式）、工作组分划无关、路由在硬件上报告 `Gpu` 且与直接 dispatch 一致。
- 本文档表格里的 CPU ↔ GPU 数字来自仓外对照程序（复刻 host 侧预计算并调用
  真实 `SdfContactCache::solve`）；仓内断言用的是 `text/reference/` 的整数孪生与
  f32 孪生。

## 未完成边界

- **滚动阻力通道未实现**：kernel 只做法向 + 两向库仑摩擦。启用
  `SdfRollingConfig::enabled` 的批不能走 GPU 路径。
- **sleep 过滤未实现**：kernel 不读睡眠位。走 GPU 前必须由 host 滤掉 sleeping 体
  （CPU 的 `skipped_sleeping` 语义）。
- **暖启动缩放未实现**：ABI 假定 host 已把暖启动冲量乘上 `warm_start` 再打包。
- **核内不做收敛早退**：要逐位对上 CPU，调用方必须传
  `convergence_impulse_tolerance = 0`。默认配置是 `1.0e-4`，非零时 CPU 会提前退出，
  两者差异的上界见上表。
- **未接入引擎真实 tick**：替换 `SdfContactCache::solve` 调用点的改动落在
  `pkg/prism_world_physics_bridge/**`，在本轮写集之外。
- 偏心 fixture 的 CPU ↔ GPU 数字只能用仓外对照程序测，因为仓内 crate 无法依赖
  `prism_world_physics_bridge` 而不改写 `Cargo.lock`。

## 决策点

1. **定点而非 f32**：需求禁止平台相关浮点不确定性。Q16.16 让「核内零浮点」成为可
   断言的性质（naga 门禁），代价是 `2^-16` 的表示误差——已量化到实测 25–435× 的余量。
2. **一接触一线程替代图着色**：`prism_physics_gpu` 的 TGS 求解器用接触图着色来处理
   共享刚体；SDF 球批的接触按构造独立，不需要着色，也不引入颜色顺序这一层。
3. **不做核内全局归约**：早退需要跨线程的 `max(delta)`，会破坏「工作到线程」的全函数
   映射。用 `tolerance = 0` 的契约换取确定性，并给出早退情形下的可验证上界。
4. **回退做成路由 + 计数**，而不是在 GPU crate 里再写一遍 CPU 求解器：
   `docs/CODE_RULES.md` §8.1 禁止把 CPU 金色孪生放进生产路径，且真回退应当复用引擎
   已有的 `solve`。
5. **真实 CPU 对照放仓外**：`Cargo.lock` 在写集外，任何新 dev-dependency 都会改写它。
