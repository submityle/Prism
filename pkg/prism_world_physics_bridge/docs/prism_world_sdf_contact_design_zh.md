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
