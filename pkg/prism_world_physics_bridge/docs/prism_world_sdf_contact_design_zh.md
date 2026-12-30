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

- 角速度耦合的堆叠稳定性没有单独建场景（球体无滚动约束，本场景里 ω ≈ 0），有朝向的盒子堆叠未经测量。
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
