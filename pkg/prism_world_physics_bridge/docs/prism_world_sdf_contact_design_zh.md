# SDF Contact 长堆叠求解与休眠（世界 SDF 物理接触）

## 1. 问题与边界

`SdfContactCache` 在 v0.1.0 已经做到「跨 tick 持久接触 + 暖启动冲量」，5 球 180 tick 的最大穿透从
0.19193 m 降到 0.00255 m。但那条证据是在 `velocity_iterations = 1` 且只有 5 个球时取的；球数一多，
每 tick 的重力冲量沿接触链向下累积，而位置修正只有一次 20% 的松弛，两者在有限迭代下停在更大的穿透上，
表现为整列缓慢下沉。改造前实测（300 tick，`velocity_iterations = 1`）：

| 球数 | 最大穿透 | 顶部下沉 | 残余速度 | 状态 |
| --- | --- | --- | --- | --- |
| 5 | 0.001320 m | 0.006457 m | 1.0e-8 m/s | 静止 |
| 8 | 0.005657 m | 0.032668 m | 1.9e-3 m/s | 静止但下沉明显 |
| 16 | 0.030988 m | 0.296471 m | 0.427572 m/s | **未静止，仍在滑落** |

16 球在 300 tick 后残余速度 0.43 m/s，说明它根本没有收敛，只是被 `max_correction_speed_m_s` 限住了
每 tick 的修正量。这条「长堆叠」路径此前没有覆盖，也没有静止判定，于是引擎即便堆叠已经稳定，仍然
每 tick 做全额求解，抖动与算力都无法回收。

本文记录本次改造的两件事：**多轮交替求解**（改善收敛）与**休眠**（稳定后停止求解），以及两者的
预算、fail-closed 与确定性边界。写集仅 `sdf/contact_cache.rs`、`text/unit/sdf_contact_cache.rs`、
本文与 `docs/version/v0.1.0.md`；`broad_phase.rs`、`sphere_batch.rs` 未改，`prism_physics_core` 未改。

## 2. 公开 API

新增类型（`sdf` 与 crate 根均重导出）：

| 项 | 作用 |
| --- | --- |
| `SdfSolveOrder { Key, Depth }` | 一轮扫描内接触点的访问顺序。`Key` 是 v0.1.0 顺序；`Depth` 按穿透从深到浅、同深按 `SdfContactKey` 全序。`Default = Key` |
| `SdfSleepConfig` | 休眠判定阈值、唤醒阈值与休眠体预算。`Default` 关闭休眠（保持既有「每 tick 全解」语义），`SdfSleepConfig::enabled()` 是调好的开启组合 |
| `SdfSleepReport` | 每 tick 的休眠统计：`sleeping`/`awake`/`fell_asleep`/`woke`、四种唤醒原因计数、`quiet_ticks_max`、`pruned` |
| `SdfBodySleep { Awake, Sleeping }` | 单体的休眠状态，`is_sleeping()` 只读判定 |

`SdfContactSolverConfig` 新增四个字段（`new` 的六参签名不变，新字段取 `Default`）：

| 字段 | 范围 | 默认 | 含义 |
| --- | --- | --- | --- |
| `position_rounds` | 1..=8 | 3 | 每 tick 的「`velocity_iterations` 次速度扫描 + 1 次位置修正」轮数。`1` 等于 v0.1.0 的单轮行为 |
| `max_iterations` | 1..=256 | 32 | 一次 solve 允许跑的速度扫描总上限 |
| `convergence_impulse_tolerance` | 有限，≤0 关闭 | 1.0e-4 | 一轮内没有任何接触的冲量变化超过它即视为收敛，提前结束 |
| `solve_order` | `Key`/`Depth` | `Depth` | 一轮内的访问顺序 |

配套方法：`SdfContactSolverConfig::with_stack_policy(position_rounds, max_iterations, tolerance, order)`
（校验后返回 `Result`）、`SdfContactSolverConfig::validate()`。

`SdfContactSolveReport` 新增：`skipped_sleeping`（本 tick 因休眠跳过的接触数）、`iterations_run`、
`position_rounds_run`、`max_impulse_delta`、`converged`、`work`（接触约束求值次数）、`sleep: SdfSleepReport`。

`SdfContactCache` 新增：`sleep_config()`、`set_sleep_config()`、`sleep_state(body)`、`is_sleeping(body)`、
`sleeping_bodies()`、`sleep_report()`、`wake(body)`、`wake_all()`。

新增错误：`IterationBudgetExceeded { required, limit }`、`SleepBudgetExceeded { required, limit }`、
`InvalidSleepConfig { field }`；求解器配置越界仍是既有的 `InvalidSolverConfig { field }`。

## 3. 求解策略

### 3.1 为什么是「多轮交替」而不是「加迭代次数」

位置修正是 `min(baumgarte·(pen − slop), max_correction_speed·dt)`。单轮里它只做一次，于是每 tick 只能
消掉 20% 的剩余穿透；而重力每 tick 又加一份新的穿透。二者在「深接触被邻居压住」的堆叠里形成平衡点，
平衡点的深度随球数增长——这正是上表 16 球 0.031 m 的来源。单纯的 `velocity_iterations` 增大只能把速度
残余压小，压不住这个几何平衡点（改造前 `velocity_iterations = 4` 时 16 球仍有 0.0066 m / 0.070 m 下沉）。

一次 20% 松弛、重复 `r` 轮，理论残余是 `(1 − baumgarte)^r`，3 轮即把几何残余压到 0.8³ ≈ 0.51，与实测
（16 球 1 次扫描：0.005657 → 0.001081，约 5.2×）方向一致。关键是**每轮之后立刻做一次速度扫描**：位置
修正改变了接触几何，若不在新几何上重算冲量，暖启动的下一 tick 会把旧冲量当成解，产生能量注入。所以是
「速度扫描 × k → 位置修正 → 速度扫描 × k → 位置修正 …」的交替，而不是「k·r 次速度扫描再一次性修正」。

### 3.2 `Depth` 顺序

`Key` 顺序把 `(body_a, body_b)` 规范化后排序，等价于按 handle 顺序扫描。堆叠若是自下而上 spawn，这恰好
是「先深后浅」；但 spawn 顺序由上而下时，`Key` 顺序会把载荷从浅端传到深端，一轮里传不完整。`Depth`
按穿透降序、同深按 key 升序给出一个**全序**（`total_cmp` + `Ord`），不依赖 handle 分配顺序。

顺序是接触集合的纯函数：同样的接触集合永远得到同样的访问序，不引入时钟、随机数或哈希迭代。它是公开
配置项而不是内部启发式，因为「确定性 + 可复现」要求调用方能固定它。

### 3.3 收敛判据与上限

- 收敛判据：一轮速度扫描内，所有接触的冲量变化最大值 ≤ `convergence_impulse_tolerance`。
- 命中判据后：本轮的**位置修正仍要执行**（几何可能还没修完），轮末若「已收敛且本轮没有产生任何位置
  修正」才结束整个 solve，`converged = true`。
- 上限：`iterations_run` 永不超过 `max_iterations`；`velocity_iterations * position_rounds > max_iterations`
  在配置校验阶段就被拒绝（`IterationBudgetExceeded`），不会在 tick 中途悄悄截断。
- 关闭收敛判据（`convergence_impulse_tolerance = 0.0` 或负值）时，跑到 `position_rounds` 轮为止，
  这正是复现 v0.1.0 逐位结果的模式。

### 3.4 位置修正的每 tick 预算

`max_correction_speed_m_s · dt` 现在是**每 tick 每个接触点的总位移上限**，不是每轮上限。多轮共用一份
预算（`applied_correction` 记已用量），否则 3 轮会把允许的修正速度偷偷放大 3 倍。既有测试
`penetration_recovery_is_bounded` 断言位移恰为 `4.0 · dt = 0.06666667 m`，实现按此收紧。

## 4. 休眠

### 4.1 静止判据

单体在某一 tick 满足全部条件即记「安静 tick」：

- 至少有一个 matched 接触（悬空体不休眠）；
- `|v| ≤ linear_speed_m_s`（默认 0.02）、`|ω| ≤ angular_speed_rad_s`（默认 0.05）；
- 该体所有接触的最大穿透 `≤ penetration_tolerance_m`（默认 0.01）；
- 最大穿透相对上一 quiet tick 的变化 `≤ penetration_drift_m`（默认 5.0e-4）。

连续安静 tick 数累加到 `quiet_ticks`（默认 30）才入睡；任何一条不满足则计数清零。这是滞回，避免在阈值
边缘反复翻转。

### 4.2 岛一致性（本次的关键修正）

第一版是逐体判定，实测出现「t=30 睡 2 个 → t=40 全部醒来」的抖动：休眠体仍被清醒的邻居当作支撑，
邻居继续下沉，一 tick 后邻居的位移就把休眠体唤醒，如此往复；同时穿透从 0.000335 缓慢爬到 0.000773。

修正为**按连通分量（岛）判定**：以 `sleep_links`（本 tick 每个接触的两端）做最小索引导根的并查集，
岛内所有成员的安静计数取**最小值**，最小值达到 `quiet_ticks` 时整岛同时入睡。这样「压在别人身上睡觉」
不可能发生，休眠体与清醒体永远不共处一岛（唤醒规则保证）。

并查集只在固定顺序的 entry 数组上做，根取最小索引，路径压缩是确定性操作，不引入哈希或指针顺序。

### 4.3 唤醒规则

每 tick 在构建求解点之前跑一次唤醒判定，对已休眠的 entry 依次检查（顺序固定，结果与顺序无关）：

| 原因 | 条件 | 计数 |
| --- | --- | --- |
| 支撑消失 | 本 tick matched 接触数 < 入睡时记录的 `support_contacts` | `woke_support_removed` |
| 邻居清醒 | 任一接触对端不处于 Sleeping（级联，直到不动点） | `woke_neighbor_awake` |
| 被移动 | 当前位置与入睡锚点距离 > `wake_displacement_m`（默认 2 mm） | `woke_displaced` |
| 外力 | `|v| > wake_speed_m_s` 或 `|ω| > wake_angular_speed_rad_s`（调用方直接施加冲量留下的速度） | `woke_external_force` |

外加显式入口 `wake(body)`（返回是否真的唤醒了什么）与 `wake_all()`。唤醒只清状态，不恢复速度：重力会
自然接管。入睡时把速度清零，因此调用方即便忘了跳过积分，位置也不会漂移。

### 4.4 调用契约

休眠体的接触**仍然生成、仍然缓存、仍然出现在 `manifolds()` 与碰撞查询里**，只是不进入求解点
（`skipped_sleeping` 计数）。调用方对 `is_sleeping(body)` 为真的体应跳过重力与积分——本仓库的测试
`StackRig` 就是这么写的。休眠默认关闭（`SdfSleepConfig::default()`），因为它改变的是调用方的
tick 语义；`SdfSleepConfig::enabled()` 给出可直接用的阈值组合。

## 5. 预算与 fail-closed

| 预算 | 位置 | 超限行为 |
| --- | --- | --- |
| 每 tick 接触数 | `SdfContactCacheLimits::max_contacts_per_tick` | `GenerateBudgetExceeded`（既有） |
| 常驻接触数 | `SdfContactCacheLimits::max_contacts` | `ContactCapacityExceeded`（既有） |
| 每 tick 速度扫描 | `SdfContactSolverConfig::max_iterations` | 配置期 `IterationBudgetExceeded`；运行期 `iterations_run` 不可越界 |
| 休眠体数 | `SdfSleepConfig::max_sleeping_bodies` | `SleepBudgetExceeded` |
| 休眠登记容量 | `SdfContactCache::new` 里 `try_reserve_exact` | `AllocationFailed` |

休眠登记发生在 solve 的**最前面**（构建求解点之前、任何世界变更之前），所以 `SleepBudgetExceeded`
被返回时该 tick 没有移动过任何刚体——测试里用「拒绝前后位置逐位相等」断言了这一点。三个新预算都不做
静默截断。

## 6. 确定性论证

- 无 `HashMap` 迭代：接触记录是按 key 排序的 `Vec`，休眠登记也是按 `body_order` 排序的 `Vec`，
  并查集在定长数组上跑、根取最小索引。
- 无时钟、无随机：所有阈值来自配置，所有顺序来自 `Ord`/`total_cmp`。
- 睡眠 tick 序列是状态的一部分：`fell_asleep`/`woke` 逐 tick 记录在 `SdfSleepReport`，测试
  `sleep_trace_replays_field_for_field` 把两次独立运行的 trace 逐字段比较（`to_bits()` 级别）。

## 7. 验证证据（真实执行）

命令：`CARGO_TARGET_DIR=/private/tmp/prism-t-stacksleep CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
CARGO_BUILD_JOBS=2 cargo test -p prism_world_physics_bridge --offline`。

「旧策略」= `position_rounds = 1, solve_order = Key, convergence_impulse_tolerance = 0.0`，即与
v0.1.0 逐位等价的模式（5 球 180 tick 复现 0.002552 m，与已发货数字一致）。

### 7.1 长堆叠穿透与下沉（300 tick，16 球列，单位 m）

| 场景 | 最大穿透 | 顶部下沉 | 残余速度 | solve work |
| --- | --- | --- | --- | --- |
| 8 球，1 次扫描，旧 | 0.005657 | 0.032668 | 1.93e-3 | 4800 |
| 8 球，1 次扫描，新 | **0.001081** | **0.008891** | 1.2e-7 | 14400 |
| 16 球，1 次扫描，旧 | 0.030988 | 0.296471 | 0.427572 | 9600 |
| 16 球，1 次扫描，新 | **0.002729** | **0.032018** | 0.017961 | 28578 |
| 16 球，4 次扫描（新默认），旧 | 0.006625 | 0.070159 | 2.39e-3 | — |
| 16 球，4 次扫描（新默认），新 | **0.001880** | **0.022375** | 2.78e-5 | — |

倍数：8 球穿透 5.2×、下沉 3.7×；16 球 1 次扫描穿透 11.4×、下沉 9.3×；16 球 4 次扫描穿透 3.5×、
下沉 3.1×。work 上升是 3 轮替换 1 轮的直接代价，换来的是收敛；休眠会把稳定后的 work 归零。

### 7.2 休眠与 work 下降

16 球列（`SdfSleepConfig::enabled()`）：**第 83 tick 整列入睡**，16 条接触记录全部保留（碰撞查询不受
影响）。入睡前的清醒阶段累计 work 19488；之后 30 个 tick 的 work 为 **0**，每 tick `skipped_sleeping = 16`
（30 tick 共 480）。穿透冻结在入睡值，不再缓慢爬升。

### 7.3 复现性

同一场景独立跑两遍，逐 tick 的 `(tick, sleeping, fell_asleep, woke, work, max_penetration.to_bits(),
top_y.to_bits())` 全部相等，包含入睡 tick（83）与唤醒 tick 序列。v0.1.0 的 `identical_input_replays_bit_for_bit`
仍然通过。

### 7.4 唤醒路径

撤掉地面查询（底部支撑消失）后，**同一 tick** 内：`woke_support_removed = 1`（底层），
`woke_neighbor_awake = 7`（级联），`sleeping = 0`。随后 30 tick 顶部 y 从 1.494292 m 落到 0.256702 m，
断言「位置变化方向向下且幅度 > 0.5 m」，即整列确实开始自由下落而不是悬停。

外力唤醒（3 球）：对休眠体施加冲量后 `woke_external_force = 1`、`woke_neighbor_awake = 2`，无需显式调
`wake`。

### 7.5 预算 fail-closed

| 构造 | 结果 |
| --- | --- |
| `with_stack_policy(4, 9, 0.0, Key)` | `IterationBudgetExceeded { required: 16, limit: 9 }` |
| `position_rounds = 0` | `InvalidSolverConfig { field: "position_rounds" }`（`solve` 与 `SdfContactCache::new` 都拒绝） |
| 4 球列 + `max_sleeping_bodies = 2` | `SleepBudgetExceeded { required: 3, limit: 2 }`，且该 tick 未移动任何刚体 |
| `quiet_ticks = 0` | `InvalidSleepConfig { field: "quiet_ticks" }` |

### 7.6 测试规模

`cargo test -p prism_world_physics_bridge --offline`：9 个 suite 共 86 项 + 1 个文档测试全绿，
1 个既有的 wall-clock 基准被 `ignore`。其中 `sdf_contact_cache` 由 10 项增到 16 项（新增 6 项，未改既有
10 项）。

## 8. 八维评估

| 维度 | 结论 | 依据 |
| --- | --- | --- |
| 正确性 | 通过 | 既有 10 项接触测试全绿；16 球 4 次扫描残余速度 2.78e-5 m/s；穿透回到 2 mm 量级 |
| 确定性 | 通过 | 无 HashMap/时钟/随机；两次独立运行的 sleepy trace 逐位相等；`Depth` 是 `total_cmp` 全序 |
| 稳定性（长堆叠） | 显著改善 | 16 球 1 次扫描：穿透 11.4×、下沉 9.3×、残余速度从 0.43 m/s（未收敛）降到 0.018 m/s |
| 性能（work） | 清醒期 +3×，稳定后归零 | 3 轮替换 1 轮；休眠后 work = 0，`skipped_sleeping = 16`/tick |
| 内存 | 有界 | 全部新增缓冲在 `new` 里 `try_reserve_exact`：休眠登记按 `max_sleeping_bodies`，链接与统计按 `2·max_contacts`，顺序表按 `max_contacts`；tick 内零分配 |
| 可报告性 | 通过 | `SdfSleepReport` 逐原因计数 + `iterations_run`/`work`/`converged`/`max_impulse_delta` |
| fail-closed | 通过 | 3 个新预算都报错；休眠登记在世界变更之前，拒绝时刚体位置逐位不变 |
| 兼容/可维护 | 单向 | `new` 六参签名不变、默认休眠关闭；破坏性点仅「结构体字面量构造报告/配置需补新字段」，本版本未发布，已在 `v0.1.0.md` 记录 |

## 9. 未覆盖项

- 角速度耦合的堆叠稳定性只在单个盒上测量过（§14.1–14.2）；盒与盒之间的堆叠、盒压在球上的岛级休眠
  组合仍未经测量（球体 ω≈0 的既有场景覆盖不到滚动约束）。
- 休眠体只挡「不求解」，没有做「休眠体从岛中移除后重新建岛」的增量优化；每 tick 重建并查集是
  `O(entries α)`，当前规模下不是瓶颈，但没有大场景基准。
- 唤醒判据没有覆盖「支撑体被销毁」这一路（依赖 `support_contacts` 下降间接发现），也没有覆盖
  `remove_body` 后 entry 立即失效的显式路径——靠 `pruned` 计数与下个 tick 的 `support_removed` 处理。
- 与 `prism_physics_core::sleep` 的 `SleepConfig` 尚未统一：那边是全局时间判定，这里是接触缓存内的
  岛判定，两套阈值需要调用方各自配置（见决策点 4）。

## 10. 决策点记录

1. **多轮交替 vs 只加 `velocity_iterations`**：选了交替。理由是几何平衡点由位置修正轮数决定，只加
   速度扫描压不住（改造前 4 次扫描 16 球仍下沉 0.070 m）。
2. **`Depth` 作为新默认**：选 `Depth`。理由是它不依赖 spawn 顺序；`Key` 保留为公开枚举值，用于
   复现 v0.1.0 逐位结果。
3. **休眠默认关闭**：选关闭。休眠改变调用方的 tick 语义（必须跳过重力/积分），默认开启会让既有调用
   方在半知情状态下拿到冻结的堆叠。`SdfSleepConfig::enabled()` 提供开箱组合。
4. **岛判定而不是逐体判定**：逐体实测抖动（睡 2 个 → 下一 tick 全醒，穿透 0.000335 → 0.000773），
   岛判定是唯一能同时满足「不抖」与「确定性」的形式。
5. **位置修正预算按 tick 共享**：多轮共用 `max_correction_speed_m_s · dt`，避免轮数偷偷放大允许速度；
   代价是深穿透在单 tick 内不会被修完，需要多 tick 摊还（既有测试已按此断言）。
6. **休眠登记前移**：`SleepBudgetExceeded` 必须在任何世界变更之前抛出，因此登记放在 solve 开头，
   而不是等到判定入睡时再插入。

## 11. 有朝向刚体：定点形状与朝向

球路径的接触点是球心沿法线推出的单点，天然没有抗倾覆力矩：球在地形上只会滚动或滑动，不会「站着」。
要让盒子立在 SDF 地形上，需要两样东西——可整数表达的姿态，以及**一个面上多个支撑点**。

形状与朝向都不引入 `f32` 作为判定依据（`clippy.toml` 禁 CPU 侧直接三角函数，四元数只在入口出现一次）：

- `SdfFixedBasis`：`Q16.16` 定点 3×3 基，`SDF_ORIENTATION_ONE = 65_536`，列 `axis` 是局部轴
  `axis` 在世界中的方向，故 `rotate(local) = Σ local[axis] · column(axis)`。
- `SdfOrientedBox { half_extents_mm: [u32;3], basis }`：半长必须是毫米整数且非零、不超过
  `SDF_MAX_HALF_EXTENT_MM = 1_000_000`（一公里，保证角点运算不越出 `f64` 精确整数区间）。

校验全部在构造期，量化后逐项用整数比较（`SdfFixedBasis::validate`）：

| 检查 | 判据 | 错误 |
|---|---|---|
| 四元数有限 | 四个分量 `is_finite` | `NonFiniteOrientation` |
| 四元数单位 | `|len² − 1| ≤ 1e-2` | `NonUnitOrientation { length_squared_milli }` |
| 列单位长 | `|len² − ONE²| ≤ 4·ONE` | `NonUnitBasis { axis }` |
| 列正交 | `|dot| ≤ 4·ONE` | `NonOrthogonalBasis { first, second }` |
| 右手非退化 | `det` 距 `ONE³` 不超过 `8·ONE²` | `DegenerateBasis` |
| 半长非零 | 三个轴都 `> 0` | `ZeroHalfExtent { axis }` |
| 半长上限 | 三个轴都 `≤ SDF_MAX_HALF_EXTENT_MM` | `HalfExtentOutOfRange { axis }` |

`SdfShapeError` 是独立枚举（不扩 `SdfContactCacheError`），盒批用 `From` 映射。构造成功后
`SdfFixedBasis` 不可变，消费者（接触生成、休眠判据、测试）永远不需要二次校验。

## 12. 盒 vs SDF 的多点接触生成

`SdfBoxContactBatch` 每次生成对每个盒做 `SDF_BOX_QUERIES_PER_BOX = 5` 次查询：

1. 读活体姿态 → `SdfFixedBasis::from_quat` → `SdfOrientedBox`（零边长/非单位姿态在此被拒，早于任何查询）。
2. 查询盒心，得到参考外法线。
3. `support_face(direction)`：在定点基上比较 `dot(column(axis), direction)` 的绝对值，取最大者与符号，
   返回 `(axis, sign)`——不需要 `acos`/`atan2`。
4. 按**固定顺序**取该面 4 个角点：其余两轴按 `(-,-) → (-,+) → (+,+) → (+,-)` 排列
   （`support_face_corners_mm`），每个角点做一次 SDF 查询。
5. `distance_mm ≤ 0` 的角点成为接触点：`point_b` = 角点，`point_a = point_b + n · penetration`，即与球路径
   同一约定 `point_a − point_b = penetration · normal`（SDF 是 `body_a`/静态，盒是 `body_b`）。
   manifold 法线取**最深角点**的梯度，故平面上的 4 个点共法线、各有自己的穿透。

四个点不是「取最深的一个」：4 条法向冲量沿面分布，支撑多边形才给得出抗倾覆力矩；只有 1 个点时
求解器每 tick 都要把倾覆旋转的角动量打掉，表现为抖动而非站立（见 §14 的对照组）。

稳定性来自两处固定：角点顺序固定（不按深度排序）、`feature` 用角点序号（`0..=3`），因此同一姿态
两次生成输出逐位一致，且 `SdfContactKey`（`body_a`/`body_b`/`sphere`/`feature`）能让暖启动与岛级休眠
原样复用——盒路径没有第二套 key。

缓存接入（`SdfContactCache`）：

- `generate_boxes(&mut self, batch, snapshot, world) -> Result<SdfBoxGenerateReport, SdfOrientedContactError>`：
  先检查 `open`/`generated`，再用 `batch.worst_case_contacts()`（盒数 × 每盒点数上限）对
  `max_contacts_per_tick` 做**窄相位之前**的预检，然后 `stage_query` + `commit_staged`——
  排序、容量、TTL、材质合并全部沿用既有实现（`stage_generated` 与 `stage_generated_boxes` 共用
  `stage_query`，差异只在 ordinal 反查）。
- `solve_boxes(&mut self, world, dt)`：滚动通道开启时先扫常驻接触的最大 `|rolling_impulse|`，超上限立刻
  返回 `RollingImpulseBudgetExceeded`（世界未被写），否则等价于 `solve`。
- `SdfOrientedContactError { Cache, Box, ContactBudgetExceeded, RollingImpulseBudgetExceeded, UnknownBox }`，
  `From` 映射两个被包裹错误；因含 `f32` 只实现 `PartialEq`。

## 13. 滚动摩擦：力矩通道

库仑摩擦作用在**接触点的切向速度**上（`impulse = mass_tangent · Δv`），它把滑动变成滚动，但对已经
纯滚动的球不做功。滚动阻抗是另一件事：它是一个**力偶**，只作用在相对自转上，不改变法向/切向冲量。

每个接触点两个通道 `i = 0,1`，轴 `a_i = basis_i`（切平面正交基，与切向摩擦同基）：

```
ω_rel = ω_b − ω_a                 (接触点相对角速度)
g_i   = a_i · ((I_a⁻¹ + I_b⁻¹) a_i)     (可动体逆惯量之和；不可动体贡献 0)
s_i   = ω_rel · a_i
L_i'  = L_i − (1/g_i) · s_i       (沿 a_i 施加 Δ 使该轴角速度变化 g_i·Δ)
limit = min(μ_r · N · R, max_angular_impulse_ns)
L_i'' = 圆盘截断(L_i', limit),  R = max(|r_a|, |r_b|),  N = 本 tick 累积法向冲量
```

- 截断是圆盘的（`|L| ≤ limit`），不是逐轴盒式，否则两个通道会互相「借」预算。
- `N` 取**当前**累积法向冲量（`velocity_sweep` 内实时读 `point.normal_impulse`），所以滑动越重、可用
  滚动阻力越大；`max_angular_impulse_ns` 是绝对上限，防止极端法向冲量注入无界自转。
- 施加方式是 `apply_torque_impulse(body_b, ΔL₀a₀ + ΔL₁a₁)` 与 `apply_torque_impulse(body_a, −…)`，
  纯角冲量，不动线速度。
- 暖启动：`SdfPersistentContact.rolling_impulse: [f32;2]` 跨 tick 保留，`solve` 在法向/切向暖启动之后
  按 `warm_start` 缩放并圆盘截断后施加；`g_i ≤ 0`（两侧都不可动）时通道失效，`1/g` 记 0。
- 报告：`rolling_contacts`（通道生效的接触数）、`rolling_started`（收到暖启动角冲量的接触数）、
  `total_rolling_impulse`（末态 `|L|` 之和）。

**语义边界（必须记住）**：滚动阻抗只能消耗自转，不能把滑动变成滚动。斜坡上「滑动 → 纯滚动」是库仑
摩擦做的；`μ_r` 的作用是让已经纯滚动的球减速。`μ_r` 大到超过摩擦可提供的力矩时，球会先出现滑移再
继续滚动，而不是静止。

## 14. 验证证据（真实执行，2026-12-30）

场景：`wide_flat_snapshot`（水平地形，1 SDF 单位 = 1 mm）、`slope_snapshot`（`y = 0.08x`，8% 斜坡），
`dt = 1/60 s`，盒 `half_extents_mm = [100, 50, 100]`、2 kg，球 `R = 0.1 m`、1 kg，求解器 `stacking_solver(8)`
（4 次速度扫描、3 轮位置修正、`Depth` 顺序）。重力/积分由测试自己推进（与既有球测试一致）。

### 14.1 盒静止在地形上：多点 vs 单点（240 tick）

| 指标 | 4 点/盒 | 1 点/盒（对照） |
|---|---:|---:|
| 末态中心 y (m) | 0.04927 | 0.04309 |
| 下沉量 (mm) | 0.73 | 6.91 |
| 末态倾角 (°) | 0.0000 | 3.71 |
| 末态 \|ω\| (rad/s) | 0.000 | 3.09 |
| 最大穿透 (mm) | 1.0 | 20.0 |
| 接触数 | 4 | 1 |

单点组的倾角在 240 tick 内于 0.31°–4.51° 间来回摆动、`|ω|` 3–4.6 rad/s，**永不收敛**；它不是「翻倒」，
而是每 tick 被单点把旋转打掉、下一 tick 又被重力重新加上去，所以测试断言用「`|ω| > 1`、下沉 > 4 mm、
穿透 > 4 mm」而不是「倾角 > 5°」。

时间序列（tick：4 点 y / 1 点 y / 1 点倾角° / 1 点 `|ω|`）：
`0: 0.0493/0.0493/0.00/0.00`、`40: 0.0493/0.0415/0.31/2.24`、`80: 0.0493/0.0414/0.41/2.24`、
`120: 0.0493/0.0421/4.15/3.85`、`160: 0.0493/0.0444/4.51/4.52`、`200: 0.0493/0.0453/3.12/3.92`。

### 14.2 倾斜 15° 自行落平（300 tick）

绕 X 轴 15°、从 y = 0.08 释放，4 点/盒：倾角 `15.000°`（tick 0–1）→ `12.293°`(2) → `8.708°`(3) →
`4.249°`(4) → `1.055°`(5)，**第 5 tick 进入 2° 以内**；末态倾角 `0.056°`、`|ω| = 0`、`y = 0.04957 m`、
4 条接触，到 tick 300 不再变化（无抖动）。

### 14.3 斜坡上的滑动 vs 纯滚动 vs 滚动阻抗（90 tick）

| 配置 | 位移 (m) | 末态 \|ω\| (rad/s) | 接触点滑移 (m/s) |
|---|---:|---:|---:|
| 无摩擦（`PhysicsMaterial::FRICTIONLESS`，无滚动阻抗） | 0.8899 | 0.0729 | 1.166（滑动） |
| 库仑摩擦 0.5，无滚动阻抗 | 0.6364 | 8.3577 | 0.00291（纯滚动） |
| 库仑摩擦 0.5 + `SdfRollingConfig::new(0.05, 5.0)` | 0.2173 | 2.0670 | 0.00039（纯滚动，被制动） |

后者的累积滚动角冲量 `0.088 N·m·s`，通道在 89/90 tick 生效。三行合起来说明：无摩擦时滑动、
库仑摩擦把滑动变成纯滚动、滚动阻抗再让纯滚动显著减速（位移 −66%、自转 −75%），而接触点仍未打滑。

### 14.4 确定性

同一盒场景独立跑两遍 120 tick，逐 tick 的 `position`/`orientation`/`linear_velocity`/`angular_velocity`、
每条接触的 `normal_impulse`/`tangent_impulse`/`rolling_impulse` 全部 `f32::to_bits()` 相等。

### 14.5 预算 fail-closed（每项各减一，均在世界被写之前拒绝）

| 收紧项 | 结果 |
|---|---|
| `max_boxes 1 → 0` | `BoxLimitExceeded { required: 1, limit: 0 }` |
| `max_points_per_box 1 → 0` | `InvalidPointLimit { limit: 0 }` |
| `max_points_per_box 4 → 5` | `InvalidPointLimit { limit: 5 }`（上限 4，一个面只有 4 个角） |
| `max_work 5 → 4` | `WorkLimitExceeded { required: 5, limit: 4 }` |
| `max_scratch_bytes` 减 1 | `ScratchBudgetExceeded { required, limit }` |
| 零半长 / 超上限 | `Shape(ZeroHalfExtent { axis: 0 })` / `Shape(HalfExtentOutOfRange { axis: 0 })` |
| 盒句柄 = 世界体 | `BoxIsWorldBody` |
| 非单位 / 非有限四元数 | `NonUnitOrientation` / `NonFiniteOrientation` |
| `max_contacts_per_tick 4 → 3` | `ContactBudgetExceeded { required: 4, limit: 3 }`，`contacts()` 为空、世界 fingerprint 不变 |
| 常驻滚动冲量 0.088 → cap `1e-12` | `RollingImpulseBudgetExceeded`，`solve` 未执行、世界 fingerprint 不变 |

测试规模：`cargo test -p prism_world_physics_bridge --offline` → 9 个 suite 共 92 项 + 1 doctest 全绿
（`sdf_contact_cache` 16 → 22 项），1 项既有 wall-clock 基准仍 `ignore`；`cargo fmt -p
prism_world_physics_bridge -- --check` 干净；`cargo clippy -p prism_world_physics_bridge --all-targets
--no-deps --offline -- -D warnings` 只剩既有 7 条（`sphere_batch.rs:4`、`sphere_batch.rs:376`、
`sdf.rs:472`、`sdf.rs:498`、`lib.rs:35`、`lib.rs:325`、`lib.rs:440`），本轮新增/改动文件 0 条。

## 15. 决策点记录（本轮）

1. **3×3 定点基而非定点四元数**：接触生成只需要「旋转局部偏移」与「与世界轴点积」，3×3 让这两件事
   都是整数点积；四元数只在入口出现一次（`from_quat`）。校验也更直接：列长/点积/行列式都是 `i64` 比较。
2. **支撑面 4 点而非 8 角或剪裁多边形**：地形是 SDF 场，斜面与棱接触会退化；支撑面固定 4 点，点数
   固定、key 稳定、暖启动可匹配，同时给出抗倾覆力矩。剪裁多边形会随姿态改变点数，破坏 key 稳定性。
3. **单点对照组用 `max_points_per_box = 1`**：对照组与正式路径共享全部代码，唯一差异是点数，避免
   把「路径不同」误读成「点数不同」。
4. **滚动通道同轴而非交叉**：最初写成 `[basis[1], basis[0]]` 的交叉耦合，`g = t · (I⁻¹ t)` 在交叉轴
   上对近似各向同性惯量恒为 0，通道永不生效；测试（滚动接触数为 0）当场暴露，改为同轴后
   `g_i > 0`。这条留在文档里，因为它是「公式自洽但物理不可能」的典型。
5. **`rolling_ceiling` 存绝对上限、力矩在扫描内实时算**：若在 `build_solve_point` 里用暖启动法向冲量
   算力矩，新接触的法向冲量为 0，滚动通道整个 tick 都失效。
6. **预算预检放在窄相位之前**：`ContactBudgetExceeded` 用 `worst_case_contacts()`（盒数 × 每盒上限），
   宁可误拒也不半途写世界；滚动预算预检放在 `solve_boxes` 入口，避免「解了一半才发现超限」。

## 16. 刚体对刚体：盒-盒 SAT + 参考面裁剪、盒-球闭合形式

### 16.1 问题

到 §15 为止窄相位只有「盒 vs SDF 场」一条路：盒的 5 次场查询给出支撑面 4 角。两个**刚体**之间的
接触（堆叠底盒、斜靠、球压盒）没有任何路径，只能退化到 `prism_physics_core::cuboid_cuboid`（浮点、
无预算、无持久键）。本节点补齐刚体对刚体窄相位，并把它接进同一套 `SdfContactCache` 生命周期。

### 16.2 盒-盒：15 轴 SAT + 参考面 + 侧平面裁剪

两个有朝向盒 A、B（世界中心 `d = c_B − c_A`，列向量基 `c_k`，半长 `h_k`）先做分离轴测试。任意
候选轴 `u` 上

```
sep(u) = |d · u| − r_A(u) − r_B(u),        r(u) = Σ_k h_k |u · c_k|
```

`sep > τ`（`τ = SDF_PAIR_TOLERANCE_UM = 100 µm`）即分离。候选轴 15 条：6 条面轴 `±c_k`，9 条棱轴
`c_i^A × c_j^B`（长度小于 `1e-3` 视作平行跳过）。判定全整数：`u` 是 Q16.16，`d`、`h` 是整数微米，
中间量 `i128`，比较前不引入浮点。

**为什么必须 15 轴**：只用 6 条面轴会把「两杆斜交」判成接触（棱-棱场景面轴 `sep` 比真实值深 0.3527 m），
接触点将落在空格里。

选定轴后按「面轴 / 棱轴」分派：

* **参考面路径**。取 `sep` 最负的**面轴**（深穿透时它给出正确的法线方向与面面积，棱轴在深穿透下
  会给出退化法线）。外向法线 `n` 由参考盒的列与 `sign(d · c_k^ref)` 决定，整体朝向另一盒；入射面
  取 6 个面中 `n · (s c_m^inc)` 最小者（最反向），得到入射四边形 4 角 `v_j`。
* **侧平面裁剪**（Sutherland–Hodgman）。参考面 4 条侧边给出 4 个半空间，保留
  `(v − c_ref) · (±c_p^ref) ≤ h_p^ref` 的点，逐个平面裁剪多边形；点跨平面时插值出交点并按顺序写入。
* **穿透深度与 witness**。`p(v) = h_k^ref − (v − c_ref) · n`，保留 `p ≥ −τ`。接触点
  `point_a = v + p·n`、`point_b = v`（参考盒是 A 时；参考盒是 B 时两者互换、法线取反）。
* **点数与顺序**。裁剪后点数可能 > 4，按 `p` 降序取前 4，再按参考面两个切向坐标
  `(s_0, s_1)` 字典序重排，得到与姿态无关的规范顺序（同一姿态两次调用逐位一致，换序调用只取反
  法线、精确互换 witness）。
* **裁剪为空时**回退未裁剪的入射四边形，保证退化姿态仍有接触（不致丢点）。

* **棱-棱路径**。`n` 取该棱轴，并按 `(c_hi − c_lo) · n ≥ 0` 定向（叉积本身没有符号偏好，不定向
  会让同一对盒正反两次调用给出同向法线）。两侧各取「沿 `n` 的极值角点」在其棱轴上的投影作为线段
  端点，用标准线段-线段最近点（分母 `1 − (u·v)²` 保护到 `1e-9`）得到 `p_A`、`p_B`，
  `mid = (p_A + p_B)/2`、`p = −sep`、`point_a = mid + (p/2)n`、`point_b = mid − (p/2)n`。

**对称性**：`box_box_contacts` 先按 `(center, half_extents, basis)` 的规范序比较两个盒；顺序相反时
调用同一内核后整体 `reversed()`（法线逐位取反、witness 逐位互换、深度不动）。因此「A→B / B→A 法线
取反、深度相同」是构造性成立，不靠容差。

### 16.3 盒-球：闭合形式与球心在盒内的退化

球心 `c`，盒局部系下 `local = B^T (c − c_box)`，最近点 `q_i = clamp(local_i, −h_i, h_i)`：

* **球心在盒外**（`|local_i| > h_i` 存在）：`δ = local − q`、`D = |δ|`、`n_local = δ / D`、
  深度 `p = r − D`；`p ≤ 0` 即分离。
* **球心在盒内**：取 `k = argmax_i (h_i − |local_i|)`（等值时取最小轴号，保证确定性），
  `n_local = sign(local_k) · e_k`、`p = (h_k − |local_k|) + r`。深度是「到最近面的距离 + 半径」，
  不是 0，也不是 NaN；球心正好在盒心时 `local = 0`，`sign(0) = +1` → 法线 `(1,0,0)`，深度
  `h_0 + r`，仍然可复现。

法线由盒指向球，`point_a` 在盒表面（`c_box + B(n_local · h)`）、`point_b = c − n·r`。
`sphere_box_contacts` = 内核结果 `reversed()`。

### 16.4 定点与误差界

SAT 判定、参考面选择、棱轴定向全在整数域：中心与半长是**整数微米**（`SDF_PAIR_UM_PER_M = 1_000_000`），
轴向基是 Q16.16（`SDF_ORIENTATION_ONE = 65_536`），点积 `i64`、深穿透比较 `i128`。裁剪与 witness
投影用 `f64`（多边形插值没有整数闭式），随后量化回微米整数。

误差界：中心/半长各 ≤ 0.5 µm（入口一次量化），方向 ≤ 7.6e-6 rad（Q16.16 步长），裁剪插值 ≤ 1e-12 m。
于是单点穿透误差 ≤ 2 µm，远小于 `τ = 100 µm` 与缓存 `-1e-4` 的穿透门限，不会把「刚好接触」判成
分离或反过来。`ContactManifold` 边界上才降到 `f32`（1e-7 相对误差，与既有球路径一致）。

### 16.5 键设计：为什么不与 SDF 场接触冲突

`SdfContactKey { body_a, body_b, sphere, feature }` 早已存在，本轮不扩字段：

* `body_a / body_b` 仍是规范化的 `(index, generation)` 对；
* `sphere` 槽放**规范化后的 pair ordinal**（批次内按 `(body 对)` 排序后的下标）；
* `feature` 槽放 manifold 内的点序（与球路径同义）。

不相交论证：场接触的**一端必是 SDF 世界体**——球批与盒批在构造期就拒绝 `body == world_body`，
`generate_pairs` 在 staging 期再查一次（`PairIsWorldBody`）。刚体对接触的两端都来自 pair 列表，
且同样被禁止等于世界体。因此「两端都不是世界体」与「一端是世界体」是两个互斥的键空间，复用
`sphere` 槽不可能 alias 到任何场接触。ordinal 由 `pair_ordinal()` 用 `(body 对)` 二元查表得到，
与描述符顺序无关（描述符重排后键不变，暖启动仍能匹配）。

### 16.6 生命周期与预算

`SdfPairContactBatch::new` 只做校验与排序，`generate(world, &mut Vec<ContactManifold>)` 先写私有
scratch、全部成功后一次性 `extend`（失败不留半截写）。缓存侧 `SdfContactCache::generate_pairs`
复用既有的 `open / generated` 状态机、`stage_manifold`、`commit_staged` 与同一个求解器：暖启动、
库仑摩擦、岛级休眠、位置修正全部原样生效，没有第二套求解器。

fail-closed 的五个维度：`max_pairs`、`max_contacts`（最坏点数，窄相位之前）、`max_work`、
`max_contacts_per_tick`（同样在窄相位之前，用 `worst_case_contacts()`）、常驻容量
`max_contacts`（在 `commit_staged` 写入前）。`max_points_per_pair` 不拒绝而是**按深度截断**
（保最深 N 点、保持规范序），这样「只取最深 1 点」的对照组与正式路径共享全部代码，唯一差异是点数。

错误类型独立：`SdfPairContactError`（形状、端点、预算、非有限状态）与
`SdfPairCacheError { Cache, Pair, ContactBudgetExceeded, UnknownPair, PairIsWorldBody }`，
用 `From` 映射到既有 `SdfContactCacheError` / `SdfBoxBatchError`，不扩既有枚举。

### 16.7 验证证据（真实执行，2026-12-30）

`cargo test -p prism_world_physics_bridge --offline`：9 个 suite 共 **103 项 + 1 doctest** 全绿
（`sdf_contact_cache` 22 → **33** 项，新增 11 项），1 项既有 wall-clock 基准仍 `ignore`。
`cargo fmt -p prism_world_physics_bridge -- --check` 干净；`cargo clippy -p prism_world_physics_bridge
--all-targets --no-deps --offline -- -D warnings` 只剩既有 7 条：4×`std_instead_of_alloc`
（`sphere_batch.rs:4`、`sphere_batch.rs:376`、`sdf.rs:506`、`lib.rs:42`）与 3×`collapsible_if`
（`lib.rs:332`、`lib.rs:447`、`sdf.rs:480`），本轮新增/改动文件 0 条。（`lib.rs` 的行号相对 §15
整体 +7，因为新加的 `pub use sdf::{…}` 语句被 `cargo fmt` 归到文件头部的 use 组里；测试目标另有
3 条既有告警：`sdf_contact_cache.rs:838` 的未用方法、`:995` 的 `contains()` 建议、`:1316` 的未读字段，
都不在本轮改动范围内。）下面数字均来自测试真实断言（`dt = 1/60 s`，`stacking_solver(8)`，休眠关闭）：

| 场景 | 观测 |
| --- | --- |
| 盒-盒面-面静止 240 tick（盒 `[100,50,100]` mm/2 kg，地面盒 `[500,50,500]` mm） | 每 tick 接触点 **4**（`min_contacts = 4`）、倾角 **0.000e0°**、穿透 **5.000e-4 m** 恒定、y = **0.049500**、末速 **3.953e-9 m/s**、`|ω| = 7.761e-8 rad/s`、常驻 4 条 |
| 同场景 1 点对照（`max_points_per_pair = 1`） | 倾角 **4.540°**、`|ω| = 4.538 rad/s`、y = **0.044450**（下沉 5.05 mm）、常驻 1 条 |
| 棱-棱（两杆 `[500,20,20]` mm，B 绕 X/Y/Z 复合旋转，中心 `(0,−0.037879,0.037879)`） | 1 点、法线 `(0, −0.7071, 0.7071)`（垂直两杆各 1e-4 内）、穿透 **0.003 m**（±2e-4）、witness `(0,−0.02,0.02)` 落在 rod A 的棱上；换序法线逐位取反、witness 逐位互换、深度 `to_bits()` 相同 |
| 角-面（`[100,100,100]` mm 立方体沿 `(1,1,1) → −Y` 落在大盒 y = 0.5） | 1 点、法线 `(0,1,0)`、穿透 **0.001 m**、`point_a.y = 0.5`、`point_b` 三个局部轴 `|l| = 0.1`（真角点） |
| 盒-球闭合形式（盒 `[500,500,500]` mm，球 r = 100 mm @ `(0.3,0.58,0.2)`） | 1 点、穿透 **0.02 m**、`point_a = (0.3,0.5,0.2)`、`point_b = (0.3,0.48,0.2)`（1e-9）、换序法线取反且 witness 互换 |
| 球心在盒内（球 @ `(0,0.2,0)`） | `SphereInterior`、穿透 **0.4 m** = 0.3 + 0.1、法线 `(0,1,0)`；球心正好在盒心（全局并列）→ 轴 0、法线 `(1,0,0)`、穿透 **0.6 m**，有限非 NaN |
| 盒-球静止 120 tick | 穿透 **1.000e-3 m** 恒定、y = **0.099000** 不漂移 |
| 盒-球滚动 120 tick（v₀ = 1 m/s） | 位移 **1.4347 m**、`|ω| = 7.1428 rad/s`、v = **0.7143 m/s** = ω·r（纯滚动）且 = **5/7 v₀**（滑→滚解析值） |
| 确定性 | 同场景 120 tick 两遍，逐 tick 位姿/速度/法线/穿透 `to_bits()` 全等 |
| 预算 fail-closed | `max_pairs 1→0`、`max_contacts 4→3`、`max_work 36→35`、每 tick 接触 `4→3`、常驻容量 `4→3`（二次批次需 8）全部被拒，且 5 次被拒后世界 fingerprint 不变、tick 仍 open |

### 16.8 未覆盖项与决策

未覆盖：球-球（`UnsupportedShapePair`，显式报错而非静默）；凸多面体一般化（只做盒与球）；ECS
自动注册（调用方仍需自己建 `SdfPairDescriptor`）；GPU physics；`cuboid_cuboid` 的 `retain_deepest`
风格与本次截断策略未合并（两条路径各自独立，core 侧未改动）。

决策点：

1. **15 轴 SAT 而非 8 角采样**：角点包含测试在面-面接触会丢点（面中心无角点），且点数随姿态跳变，
   暖启动键会抖。15 轴给出面/棱/角三类接触的判定与法线，代价是每对 ~O(100) 次整数比较。
2. **棱轴只在比最优面轴深 `bias` 时胜出**：`bias = max_half/1000 + τ`。深穿透时棱轴会给出与几何
   不符的斜法线，用 bias 让面轴优先；浅穿透时棱轴才接管（棱-棱场景比最优面轴深 0.3527 m）。
3. **裁剪后的规范序按切向坐标字典序**，不是按生成顺序：Sutherland–Hodgman 的写入顺序依赖裁剪
   平面顺序，切向字典序与姿态连续，保证同一姿态重复调用逐位一致。
4. **`max_points_per_pair` 截断而非拒绝**：拒绝会让「1 点对照」跑不起来；而总点数（`max_contacts`）
   与每 tick 点数仍在窄相位之前 fail-closed，安全性没有让步。
5. **键复用 `sphere` 槽放 pair ordinal**：新增字段会改 `SdfContactKey` 的布局与所有既有键，且
   「一端必是世界体」的互斥性已经足够强；ordinal 走 `(body 对)` 查表，与描述符顺序解耦。

## 17. 显式形状描述：球-球与胶囊

### 17.1 问题

§16 的配对路径只有两个特例：盒-盒与盒-球，`SdfPairShape` 里也只有 `Box` 与 `Sphere` 两个变体，
`(Sphere, Sphere)` 直接在批构造期返回 `UnsupportedShapePair`。这带来两个结构问题：

* 每加一个形状就要在批、端点解析、`resolve_pair` 三处加分支，第四个形状（胶囊）会让分派表变成
  4×4 的手写 match；
* 「形状描述」和「已放置的形状」混在一起：`SdfPairShape` 是作者描述（毫米、基），`SdfPairBox`
  是放置后的对象（微米中心 + 基），但端点解析只认后两者，没有统一类型可传。

本轮把输入收敛为一个显式形状描述，并补上球-球与胶囊三类接触（球、盒、胶囊），所有新形状走同一条
`SdfContactKey` / 暖启动 / 摩擦 / 休眠 / 预算路径。写集：`sdf/contract_pair.rs`、`sdf/oriented_shape.rs`
（未改内容，仅复核）、新增 `sdf/capsule_shape.rs` 与 `sdf/pair_shape.rs`、`sdf/contact_cache.rs`
（零改动，见 §17.8）、`lib.rs`/`sdf.rs` 的 `pub use` 追加、`text/unit/sdf_contact_cache.rs`、本文与
`docs/version/v0.1.0.md`、`docs/prism_world_system_implementation_zh.md` M7 一条。

### 17.2 形状描述与分派

| 类型 | 角色 |
| --- | --- |
| `SdfPairShape::{Sphere { radius_mm }, Box { half_extents_mm }, Capsule { half_segment_mm, radius_mm }}` | 作者侧描述；`validate()` 在批构造期拒绝零/越界尺寸 |
| `SdfPairEndpoint::{Box(SdfPairBox), Sphere(SdfPairSphere), Capsule(SdfPairCapsule)}` | 已放置的端点（微米中心 + `SdfFixedBasis`），`shape()`/`center_um()` 反查 |
| `endpoint_contacts(&a, &b) -> Result<SdfPairManifold, SdfPairContactError>` | 唯一分派表，9 行 match |
| `SdfOrientedCapsule { half_segment_mm, radius_mm, basis }` | 与 `SdfOrientedBox` 平行的描述型（段沿局部 X，`SDF_CAPSULE_AXIS = 0`） |

分派表每行都调用一个**已存在的公开内核**，没有第二份实现：

| A \ B | Box | Sphere | Capsule |
| --- | --- | --- | --- |
| Box | `box_box_contacts`（§16，复用） | `box_sphere_contacts`（复用） | `box_capsule_contacts`（新） |
| Sphere | `sphere_box_contacts`（复用，`reversed`） | `sphere_sphere_contacts`（新） | `sphere_capsule_contacts`（新） |
| Capsule | `capsule_box_contacts`（新，`reversed`） | `capsule_sphere_contacts`（新） | `capsule_capsule_contacts`（新） |

`resolve_endpoint` 现在同时处理三种形状（胶囊从 `SdfFixedBasis::from_quat` 读基，与盒共用
`read_basis` 错误映射），`SdfPairContactBatch` 只多了一次 `SdfPairShape::Capsule` 的构造期校验。
`UnsupportedShapePair` 变体与它的批内检查一并删除（破坏性变更，引擎未发布）。

### 17.3 球-球：闭合形式与同心退化

规范化键 `(center_um, radius_mm)`，`Greater` 时算 `ordered(b, a).reversed()`。深度与法线：

```
d      = c_b − c_a
depth  = r_a + r_b − |d|
n      = d / |d|            (|d| > 1 µm)
n      = (1, 0, 0)          (|d| ≤ 1 µm，同心)
```

witness：`p_a = c_a + n·r_a`，`p_b = c_b − n·r_b`。同心时深度为 `r_a + r_b`，法线取 `+X`——这是一个
明确写进文档的规则，而不是「除零得到 NaN 后被缓存拒绝」。同心的两种半径在测试里都验证了 `+X` 与
逐位取反。

### 17.4 胶囊几何与最近点对

胶囊是「线段 + 半径」：世界段端点 `c ± h·u`，`u` 是基矩阵第 0 列（Q16.16 定点，`f64` 只在计算域），
`radial` 是第 1 列。

两个可复用的最近点原语：

1. `closest_points_on_segments`（§16 已有，线段-线段，闭式 + 夹紧）——胶囊-胶囊直接用。
2. `segment_box_closest`（新增，`capsule_shape.rs`）：线段到轴对齐盒的**精确**最小距离。把线段参数化
   `p(t) = c + t·u`（`t ∈ [−h, h]`），到盒的平方距离是分段二次函数，分段点只可能是
   （a）端点 `±h`、（b）与各 slab 的交点 `(±half_extent − c_axis)/u_axis`。在每段内「哪几个轴在
   盒外」是固定的，于是曲率 `Σu_k²` 与梯度都是常数，极小点就是 `clamp(−gradient/curvature, lo, hi)`；
   段内取较小者，全段再取最小。**无迭代、无容差参数**，因此结果天然确定，也与起点无关。
   `segment_box_distance` 是同一公式的求值（`sqrt Σ max(|p_k| − h_k, 0)²`）。

### 17.5 胶囊-球与胶囊-盒

**胶囊-球**：把球心夹到线段上，`along = clamp((c_s − c_c)·u, −h, h)`，`q = c_c + along·u`，
`depth = r_c + r_s − |c_s − q|`，`n = (c_s − q)/|c_s − q|`。侧壁与端帽是同一公式的两种夹紧结果
（严格内点 / 端点），不需要分支。球心正好落在轴上时 `|c_s − q| = 0`，法线退化为胶囊的径向列
（基第 1 列），深度 `r_c + r_s`，有限且可复现。

**胶囊-盒**：把段变换到盒局部系（`basis.inverse_rotate`），先解 `segment_box_closest`：

* 最小值 > 0（段整体在盒外）：在最近点处夹紧到盒得 `offset`，`depth = r − |offset|`，
  法线是 `offset` 的单位化；按 `offset` 非零的轴数分 `CapsuleFace`(1)、`CapsuleEdge`(2)、
  `CapsuleCorner`(3)。**两点升级**：只有当段两个端点的间隙都与最小值相差 ≤ `SDF_PAIR_TOLERANCE_UM`、
  且端点方向与法线同向（点积 ≥ 0.9999）时才升级为 2 点——也就是「段整条贴在同一个面/棱上」。
  这条判据基于「沿段平方距离是凸函数，两端都取到最小值则整段都取到」，因此在端帽顶角这种只在一端
  接触的场景不会伪造第二点。
* 最小值 = 0（段穿进盒）：六个面各算「把段推出该 slab 所需的行程」
  `half_k − (c_k + h·|u_k|)`（正向）与 `half_k + (c_k − h·|u_k|)`（负向），取最大值即最浅推出方向；
  深度 = 该行程 + 半径，接触点落在获胜面上，胶囊 witness 沿法线回退一个深度，类型 `CapsuleInterior`。

### 17.6 胶囊-胶囊

规范化键 `(center_um, half_segment_mm, radius_mm, basis.columns())`。段最近点对用
`closest_points_on_segments`，`depth = r_a + r_b − |q_b − q_a|`，`n = (q_b − q_a)/|q_b − q_a|`。
退化（两段相交或重合，`|q_b − q_a| ≤ 1 µm`）分两级：

1. 轴不平行（`|u_a × u_b| > 1e-3`）：法线 = 归一化叉积，用中心差定向（`n·(c_b − c_a) < 0` 时取反），
   这是两段相交时几何上唯一合理的方向；
2. 轴平行：用第一个胶囊的径向列，同样按中心差定向。

平行、垂直、相交三种情形都不需要额外特判：夹紧求解自然给出最近点；平行时最近点对不唯一，但只要
距离与法线一致，任意一对都在声明误差界内等价。

### 17.7 定点与误差界

中心、半段长、半径都是整数微米（`SDF_PAIR_UM_PER_M = 1_000_000`），轴向基是 Q16.16
（`SDF_ORIENTATION_ONE = 65_536`）。逐项误差：

| 来源 | 上界 |
| --- | --- |
| 中心/半径量化（入口一次） | 0.5 µm / 轴 |
| Q16.16 轴向步长 | 1.33e-5 rad；在 1 km 最大尺度上 ≈ 13.3 µm，米级场景 < 1 µm |
| `f64` 计算与 witness 量化 | < 1 µm |

单点穿透误差 ≤ 2 µm，远小于 `τ = 100 µm` 与缓存 `-1e-4` 的穿透门限。`f32` 只在 `ContactManifold`
边界出现（与既有球路径一致）。胶囊的段长上限复用 `SDF_MAX_HALF_EXTENT_MM = 1_000_000`。

### 17.8 键、生命周期与预算

`contact_cache.rs` **一行未改**：`generate_pairs` 只依赖 `worst_case_contacts()` 与
`batch.generate()`，形状无关。于是新形状自动获得：

* `SdfContactKey { body_a, body_b, sphere: pair ordinal, feature: 点序 }`——同一个键空间，不与场接触
  alias（§16.5 的互斥论证不变）；
* 暖启动、库仑摩擦、岛级休眠、位置修正、`max_contacts_per_tick` 预检与常驻容量 fail-closed；
* 缓存侧的 `stage_manifold` 仍是唯一的规范化点：法线长度必须 0.5..=2.0，穿透 `< -1e-4` 拒绝，
  因此核壳给出的任何异常都会在写入世界之前暴露。

错误类型独立、不扩既有枚举：`SdfCapsuleError { ZeroHalfSegment, ZeroRadius, HalfSegmentOutOfRange,
RadiusOutOfRange, Basis }`，`From<SdfCapsuleError> for SdfShapeError`（零 → `ZeroHalfExtent{axis}`，
越界 → `HalfExtentOutOfRange{axis}`），于是 `SdfPairContactError` 与 `SdfShapeError` 的签名都没动。

### 17.9 验证证据（真实执行，2026-12-30）

`cargo test -p prism_world_physics_bridge --offline`：9 个 suite 共 **112 项 + 1 doctest** 全绿
（`sdf_contact_cache` 33 → **42** 项，新增 9 项），1 项既有 wall-clock 基准仍 `ignore`。
`cargo fmt -p prism_world_physics_bridge -- --check` 干净。下面数字均来自测试真实断言
（`dt = 1/60 s`，`stacking_solver(8)`，休眠关闭，单位 m）：

| 场景 | 观测 |
| --- | --- |
| 球-球头碰（r 0.2 / 0.2，中心距 0.3） | 1 点、法线 `(1,0,0)`、穿透 **0.1**、witness `0.2` / `0.1`（1e-9 / 1e-4） |
| 球-球斜碰（r 0.15 / 0.10，中心 `(0.12,0.16,0)`） | 1 点、法线 `(0.6,0.8,0)`、穿透 **0.05**、witness `(0.09,0.12,0)` / `(0.06,0.08,0)` |
| 球-球同心（r 0.15 / 0.20，同中心） | 穿透 **0.35**、法线 `+X`（规范序）、换序后法线逐位取反、深度 `to_bits()` 相同、全字段有限 |
| 球-球静止落球 240 tick（静态 r 0.5，动态 r 0.1 @ y = 0.599） | 每 tick ≥ 1 点、最大穿透 **1.0e-3 m**、中心高度恒定 **0.599**；首 tick `matched = 0`，次 tick `matched = 1`（暖启动复用） |
| 胶囊-球侧壁（胶囊 half 0.2 / r 0.05，球 r 0.05 @ `(0,0.09,0)`） | 1 点、`CapsuleSphere`、法线 `(0,1,0)`、穿透 **0.01**、witness y `0.05` / `0.04` |
| 胶囊-球端帽（球 @ `(0.24,0,0)`） | 1 点、最近点在段端点 `(0.2,0,0)`、法线 `(1,0,0)`、穿透 **0.06**、witness x `0.25` / `0.19` |
| 胶囊-球球心在轴上（球 @ `(0.1,0,0)`） | 穿透 **0.1**、法线 = 胶囊径向列、有限非 NaN |
| 胶囊-盒平行贴面（盒 half 0.1，胶囊 half 0.1 / r 0.02 @ y = 0.11） | **2 点**、`CapsuleFace`、法线 `(0,1,0)`、穿透各 **0.01**、盒 witness x `−0.1` / `+0.1`、y = 0.1 |
| 胶囊-盒端帽顶角（盒 half 0.1，胶囊 half 0.001 / r 0.06 @ `(0.13,0.13,0.13)`） | 1 点、`CapsuleCorner`、偏移 `(0.029,0.03,0.03)`、段距 **0.0513876**、穿透 **0.0086124**、法线 = 归一化偏移（1e-9）、盒 witness `(0.1,0.1,0.1)`；换序法线逐位取反、深度 `to_bits()` 相同 |
| 胶囊-胶囊平行（half 0.2 / r 0.05，B @ `(0.05,0.09,0)`） | 1 点、法线 `(0,1,0)`、穿透 **0.01**、witness y `0.05` / `0.04`；减掉两半径后段间最近距离 **0.09**（2e-4 内） |
| 胶囊-胶囊垂直（B 沿 Z @ `(0,0.09,0)`） | 1 点、法线 `(0,1,0)`、穿透 **0.01**、最近点对 = 两段中点 |
| 胶囊-胶囊相交（两段过同一点） | 段距 **0**、穿透 **0.1**、法线 = 轴叉积 `(0,−1,0)`（单位、有限） |
| 统一分派 | 4 个端点 × 4 个端点共 16 组：`endpoint_contacts` 与直接内核逐字段相等；不同端点换序法线逐位取反、深度 `to_bits()` 相同 |
| 确定性 | 胶囊贴面 120 tick 两遍，逐 tick 位姿/速度/法线/切向/滚动冲量 `to_bits()` 全等；120/120 tick 都有接触、最大穿透 **1.0e-3 m** |
| 预算 fail-closed | 胶囊批次准入 `(1, 2, 2, 34)`；`max_pairs 1→0` → `PairLimitExceeded{1,0}`、`max_contacts 2→1` → `ContactLimitExceeded{2,1}`、`max_work 34→33` → `WorkLimitExceeded{34,33}`；每 tick 接触 `2→1` → `ContactBudgetExceeded{2,1}`，世界 fingerprint 不变且 tick 仍 open |

`cargo clippy -p prism_world_physics_bridge --all-targets --no-deps --offline -- -D warnings`：
本轮新增/改动文件 **0 条**；crate 既有 7 条未修——4×`std_instead_of_alloc`（`sphere_batch.rs:4`、
`sphere_batch.rs:376`、`sdf.rs:506`、`lib.rs:44`）与 3×`collapsible_if`（`sdf.rs:487`、`lib.rs:334`、
`lib.rs:449`）；测试目标另有 3 条既有告警（`sdf_contact_cache.rs:838` 未用方法、`:995` 的
`contains()` 建议、`:1316` 未读字段），同样不在本轮改动范围内。

### 17.10 未覆盖项与决策

未覆盖：凸多面体一般化（仍只有盒/球/胶囊）、圆柱与圆锥、胶囊-盒的内部多点（穿入时只给 1 点）、
胶囊的转动惯量/包围体注册（调用方仍自备 `MassProperties`）、ECS 自动注册、GPU physics。
球-球的滚动接触有间接覆盖（静止落球 240 tick），但没有单独的「球在球上滚动」解析对照。

决策点：

1. **显式端点枚举而非 trait 对象**：9 行 `match` 编译期穷尽、零分配、可内联；trait 对象会让
   `endpoint_contacts` 变成虚调用，也让「哪些组合有内核」不再被编译器检查。
2. **新内核只放 `pair_shape.rs`，盒的内核不动**：盒-盒 SAT 与盒-球闭合形式被直接调用，没有复制
   一份；胶囊-盒复用盒的基与半长，不重新实现盒的几何。
3. **规范化用整数键**（`(center_um, radius_mm)`、`(center_um, half_segment, radius, columns)`）：
   与 §16 的 `order_key` 一致，描述符重排后仍逐位一致。两个端点 key 完全相同时内核无法区分主客，
   此时法线由缓存按 body 序重整（`stage_manifold` 的 `flip`），引擎语义不受影响；这条边界写进了
   测试注释。
4. **`segment_box_closest` 用分段二次精确极小而非迭代**：没有容差参数、没有初值依赖，因此确定性
   是构造性的，也便于把误差界写成闭式（只剩量化与 `f64` 舍入）。
5. **两点升级只在「整段贴同一特征」时发生**：判据是两端间隙与最小值之差 ≤ `τ` 且方向一致。放宽到
   「两点都接触」会在端帽顶角处产生一个几何上并不存在的第二点，正是 §16 决策 1 里角点采样丢点的
   反面教训。
6. **退化法线三条规则写死**（同心 `+X`、轴上用径向列、相交用叉积并定向）：它们都是单位向量、
   有限、可复现，且不依赖任何浮点比较的容差选择；比「拒绝接触」更能保持堆叠稳定。
7. **胶囊段沿局部 X、用 Q16.16 基**：与 `SdfOrientedBox` 的单位和旋转约定一致，调用方不需要学第二套
   约定；`SDF_CAPSULE_AXIS = 0` 把这件事显式化。
8. **删除 `UnsupportedShapePair`**：现在 9 种组合都有内核，保留它会留下一条永远不会命中的错误分支；
   引擎未发布，允许破坏性变更。

## 18. 凸体支撑函数与一般化 SAT（胶囊与一般凸体）

### 18.1 问题

§17 把形状对渠道从「盒/球」扩到胶囊，但每对组合仍各写一个内核，判定「这一对是否可能接触」完全靠
内核自己；预检只有 pairs / points / contacts / work 四项，无法表达「这一对要花多少次支撑函数评估」，
也无法把 SAT 复用到盒以外的组合。本轮把判定抽成「凸体 + 支撑函数」，并把支撑评估次数做成第四项
fail-closed 预算。

### 18.2 `SdfConvexBody` 与支撑函数

`src/sdf/convex_support.rs`：

| 形状 | `reach_um(axis)`（沿单位轴的支撑半径） | 特征方向 |
| --- | --- | --- |
| 盒 | `Σ half_um[i] * |dot(column_i, axis)|` | 基的三列（3 个） |
| 球 | `radius_um`（各向同性） | 无（0 个） |
| 胶囊 | `half_seg_um * |dot(axis, capsule_axis)| + radius_um` | 局部 X（轴）、径向列、第三列（3 个） |

`probe_contact(a, b)` 的候选轴 = A 的特征方向 ∪ B 的特征方向 ∪ 两者两两叉积；任一方无特征方向（球）
时追加质心连线轴。轴先规范化（取使最大分量为正的符号）并按 `AXIS_DUPLICATE_SINE = 1e-9` 去重，
所以交换 a/b 后轴集合逐位相同。逐轴算区间间隙

```
gap = |dot(c_b - c_a, unit)| - reach_a(unit) - reach_b(unit)
```

取**最大** gap：只要存在一个轴使 gap > 0，两凸体就被该轴分离（分离对任何凸体都可靠）。判据是
`gap > SDF_SAT_TOUCHING_GUARD_UM = 1e-3`（1 nm），再往下交给内核判相切。反过来「所有轴都 ≤ 0」对
盒这种多面体是重叠证明，对曲面体只是「未证明分离」，因此 `SdfSatVerdict` 明确分成 `Separated` 与
`Undecided`，内核仍然照常调用——probe 只做「确定分离时跳过内核」这一件保守的事。

- 盒-盒：3 + 3 + 9 = 15 轴（与 §16.2 的经典 15 轴一致），30 次支撑评估。
- 胶囊-盒 / 胶囊-胶囊：30 次；球-盒 / 球-胶囊：8 次；球-球：2 次。
- 轴数上限 `SDF_SAT_MAX_AXES = 16`，评估数 = 轴数 × `SDF_SAT_SUPPORT_EVALUATIONS_PER_AXIS = 2`。

`worst_case_support_evaluations(shape_a, shape_b)` 给出上述上界的闭式，供批构造期预检。

### 18.3 四项预算

`SdfPairBatchLimits::new(max_pairs, max_points_per_pair, max_contacts, max_support_evaluations, max_work)`：

| 预算 | 检查时机 | 错误 |
| --- | --- | --- |
| pairs（= 查询数） | 构造期 | `PairLimitExceeded` |
| contacts | 构造期（worst = pairs × points） | `ContactLimitExceeded` |
| support evaluations | 构造期（worst = Σ 每对上界）**且** 生成期实测累加 | `SupportLimitExceeded` |
| work | 构造期（worst = contacts + 32/pair） | `WorkLimitExceeded` |

`SdfPairBatchReport` 与 `SdfPairGenerateReport` 各加一个 `support_evaluations` 字段，ECS 的
`SdfPhysicsTickReport.support_evaluations` 直接透出。

### 18.4 胶囊退化取值表

| 退化 | 语义 | 取值 |
| --- | --- | --- |
| `radius_mm == 0` | 退化为线段（无体积） | 盒内：深度 = 最近面逃逸距离；相切于面：深度 0，不报接触 |
| `half_segment_mm == 0` | 退化为球 | 盒-胶囊与该球的 `sphere_box_contacts` 逐位一致（1 点，不再出 2 点重复 witness） |
| 两者都 0 | 拒绝 | `SdfCapsuleError::DegenerateCapsule` → `SdfShapeError::ZeroHalfExtent{axis:0}` |
| 共面 | 面内相切 | 深度 0，空流形 |
| 相切 | 深度 0 | 空流形（`is_penetrating` 要求严格 > 0） |
| 完全重合 | 法线退化 | 胶囊-胶囊用径向列（`+Y`）；胶囊-盒 interior 取盒 `+Y` 面，故 capsule→box 法线为 `-Y` |
| 法线退化 | 同心 / 轴上 / 线段相交 | 同心 `+X`、轴上径向列、相交取叉积（平行时回退径向列） |

同时修掉两个真实缺陷：`box_capsule_interior` 原本取**最远**面（与盒-球的「最近面 + 半径」语义相反，
相切线段会报 0.2 m 假深度），改为最近面；`box_capsule_flat` 在 `half_segment == 0` 时两个 slot 产生
同一 witness（求解器同一处双倍冲量），改为回退单点路径。

### 18.5 验证证据（真实执行，2026-12-31）

| 用例 | 数字 |
| --- | --- |
| 胶囊平放落地 240 tick | 倾角 ≤ 0.5°，穿透 ≤ 0.01 m，静置高度 0.120 m（±0.002），x/z 漂移 < 1e-3 m，末速 < 1e-3 m/s，角速度 < 1e-2 rad/s |
| 胶囊斜放（8° 坡，r=50 mm，v0=0.5 m/s，60 tick） | 滚出 0.798 m，库仑摩擦停止距离 0.0358 m（22×）；自旋 (24.88, -3.5e-4, -2.3e-5) rad/s，纯绕轴；轮缘速度 1.244 m/s vs 质心 1.232 m/s（差 1%） |
| 胶囊-球解析对比 | 轴端到球心 (0.05, 0.03, 0) ⇒ 深度 0.1 − 0.0583095 = 0.0416905 m，法线 (0.857, 0.5145, 0) |
| 盒-胶囊 | 深度 0.01 m、2 点、法线 +X、盒侧 witness x=0.2；抬到间隙 0.05 m 时 probe 判 `Separated`，gap 50 000 µm（±2） |
| SAT 轴数 | 盒-盒 15 轴 / 30 次评估；4.8e5 µm 间隙的胶囊-盒对判分离，跳过内核（4 tick 内 0 接触） |
| 接触键稳定 | y=0.119 起第 1 tick 即 2 个驻留接触，两 tick 键完全相同，暖启动后最大穿透不增 |
| 换序/两遍 | 8 tick 两遍指纹逐位相同；`box_capsule_contacts` 与 `capsule_box_contacts` 逐位互为镜像 |
| 四项预算各减一 | (1,2,2,30,34) 通过；pairs 0 → `{1,0}`、contacts 1 → `{2,1}`、support 29 → `{30,29}`、work 33 → `{34,33}`；被拒 tick 指纹不变、tick 未关闭 |
| ECS 端到端胶囊 | 落地 120 tick：每 tick pairs=1、applied=2，接触出现时 support_evaluations ∈ (0, 30]，静置高度 0.12 m（±0.01） |

测试规模：`sdf_contact_cache` 62 → 76，`sdf_ecs_schedule` 4 → 5。

### 18.6 未覆盖与决策

未覆盖：圆柱/圆锥/一般凸多面体的**内核**（probe 已通用，内核仍只覆盖盒/球/胶囊）；胶囊穿入盒时的
多点内部流形（只给 1 点）；滚动阻抗（§13 的力矩通道不作用于胶囊）；ECS 自动注册形状。

决策：

1. **probe 只做「确定分离」**：对曲面体「所有轴 ≤ 0」不是重叠证明，所以 `Undecided` 必须照常调用内核，
   代价是多算一次支撑，收益是绝不漏接触。
2. **取最大 gap 而非最小**：分离只需一个轴为正，取最小会把分离对判成重叠（本轮实测把 0.48 m 间隙的
   胶囊-盒对判成 `Undecided`）。间隙取 `|dot|` 使结果与操作数顺序无关。
3. **轴规范化 + 去重后才入栈**：保证 swap 后轴数、评估数、gap 逐位相同，换序无关于是构造性的。
4. **支撑评估做成第四项预算而不是统计量**：它可以被形状组合的闭式上界预检，构造期就能 fail-closed；
   实测累加再兜一次，防止上界与实际实现漂移。
5. **零半径胶囊允许存在**：线段是有明确几何的极限（深度 = 逃逸距离），比在构造期拒绝更能表达
   「细杆」；只有 `half_segment` 与 `radius` 同时为 0 才拒绝，因为那才是没有形状。
