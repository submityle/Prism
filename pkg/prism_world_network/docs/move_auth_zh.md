# 客户端移动的服务器权威校验（`src/move_auth.rs`）

版本：`prism_world_network 0.1.0`｜适用引擎：Prism（`pkg/prism_world_network`）｜状态：**SHIPPED**

客户端拥有输入设备，因此拥有**意图**，但永远不拥有**结果**。本模块是「一帧移动输入到达」与
「世界真的移动了」之间的那道缝：校验输入帧、排队、用整数运动学重算一遍、把这份声明可能说
谎的每一种方式分类，然后决定是世界移动、被纠正、还是这条连接需要重同步。

实现只依赖 `alloc`，不引入新 crate、不读时钟、不取随机、不起线程、不碰 `unsafe`、无浮点；
所有「时间」都是显式 tick。因此本文件里每条结论都可逐位复现。既有复制路径
（`session_driver.rs` / `aoi.rs` / `bandwidth.rs` / 防火墙链）**未改动**：本轮只在其外圈
加一层输入权威，不动任何既有公开 API 的语义。

## 1. 敌人模型与总约束

| 敌意 / 故障 | 约束 | 落地 |
| --- | --- | --- |
| 客户端声明比速度上限更远的位置 | 偏差超容忍带即纠正回权威位置，世界不接受声明 | `Violation::Overspeed` |
| 客户端想穿墙 / 爬不可攀爬的坡 | 几何由宿主回调给出，被挡住即整体拒绝，权威永不进实体 | `Violation::WallPass` / `UnclimbableSlope` |
| 客户端单帧瞬移 | 单帧位移超上限即传送，触发重同步 | `Violation::Teleport` |
| 客户端自己跑快 tick（时间加速） | 超前于权威 tick 有窗口上限，超出即频率异常 | `Violation::Frequency` |
| 客户端重放 / 回退 tick | 重复 tick 拒绝；回退 tick 拒绝并重同步 | `Violation::DuplicateTick` / `TickRollback` |
| 客户端跳过大量 tick 索取免费模拟时间 | 缺帧可补但窗口封顶，超出即拒绝并重同步 | `Violation::GapTooLarge` |
| 客户端与服务器因果史已分叉 | 偏差超重同步阈值即强制权威快照 | `Violation::Divergence` |
| 客户端持续顶着速度钳制要求加速 | 累计钳制帧数超阈值只标记，不罚 | `Violation::SaturationAbuse` |
| 输入字段越界（朝向） | 范围外的字段在**任何变更前**拒绝 | `Violation::MalformedInput` |
| 单 tick 打满 CPU / 内存 / 队列 / 带宽 | 四项预算 fail-closed，拒绝时账本零改动 | `MoveAuthBudget` |

四条实现纪律：生产代码零 `unwrap/expect/panic!/todo!/println!/unsafe`；拒绝路径只动诊断
计数（唯一例外：序列类违规同时置一条待发送的重同步信号）；所有上限检查都在**任何状态变更
之前**；每类违规都有独立计数，产品侧可据此区分「作弊」「丢包」「配置错误」。

## 2. 输入帧与序列规则

### 2.1 线上布局（固定 65 字节）

固定长度是刻意的：变长帧会让对端把字节预算花在长度前缀而不是意图上，而预算要在读载荷
**之前**就能判定。

| 偏移 | 字节 | 字段 |
| --- | --- | --- |
| 0 | 8 | `tick`（u64 LE） |
| 8 | 24 | 意图方向三个 `i64`（x, y, z，`FIX_ONE` 定点） |
| 32 | 1 | 意图标志位（bit0 加速，bit1 跳跃） |
| 33 | 24 | 声明的客户端位置三个 `i64` |
| 57 | 8 | 声明朝向 `declared_yaw`（`0..4096` 步） |

`MOVE_INPUT_BYTES = 65` 同时是字节预算的计量单位，`MoveInput::wire_bytes()` 返回它，因此
「编码变了但预算没变」这种事故会在测试里直接失败。

### 2.2 `submit` 的五道闸门（顺序写死）

任何一道拒绝都发生在**任何**状态变更之前，且只增加对应计数：

1. `declared_yaw ∈ 0..YAW_TURN(4096)`，否则 `MalformedInput`（拒绝）。
2. `tick > authoritative_tick + max_lead_ticks(8)` → `Frequency`（重同步）。超前是对端时钟
   跑快的证据，不是单个位置错误，所以给快照而不是丢帧。
3. `expected = last_client_tick + 1`（首帧为 `authoritative_tick + 1`）；`tick < expected`
   时，`tick == last` 判 `DuplicateTick`（拒绝），否则判 `TickRollback`（重同步）。
4. 缺帧：`gap = tick - expected`；`gap > max_fill_ticks(2)` → `GapTooLarge`（重同步）。
5. 预算四层：`Frames → InflightTicks(含补帧) → Bytes → Work`，任一超限即
   `SubmitVerdict::BudgetRefused`，只增加 `budget_rejects[kind]`。

### 2.3 缺帧策略：补帧而不是一律拒绝

丢 UDP 包是常态，不是作弊。当客户端 tick 跳过 `g` 帧时，校验器合成 `g` 个
`MoveIntent::COAST` 帧让服务器预测与客户端保持同一 tick 轴，并计入
`MoveAuthStats::filled`。只有 `g > max_fill_ticks` 才拒绝——无界缺口等于允许客户端索取
任意长度的模拟时间（时间加速作弊），因此拒绝并发重同步。

补帧是**真实**积分，不是占位：每个补帧走完整 `step(COAST)`，所以摩擦力照样生效、
重力照样作用，缺口期间的世界不会冻结。

### 2.4 反例证据（`text/unit/move_auth_tests.rs`）

| 用例 | 断言 |
| --- | --- |
| `duplicate_and_rolled_back_ticks_are_refused` | 同一 tick 提交两次 → `DuplicateTick`；回退到 0 → `TickRollback`；两者都不改动已接受的排队工作 |
| `a_client_clock_far_ahead_is_a_frequency_anomaly` | 权威 0 帧时 tick 9 → `Frequency`；把补帧窗口放宽到 8 后同一帧变 `Queued{filled:7}`，证明两道闸门彼此独立且频率闸先跑 |
| `a_small_gap_is_filled_and_a_wide_one_resyncs` | 首帧 tick 3 → `Queued{filled:2}`，出队顺序恰为 `[1,2,3]`；缺 3 帧 → `GapTooLarge` 且队列零改动 |
| `a_malformed_input_is_refused_before_anything_else` | yaw = 4096 与 yaw = -1 都拒；被拒帧不占用序列槽，下一帧仍落在 tick 1 且 `filled:0` |

## 3. 权威积分与钳制

### 3.1 固定顺序（九步，不可交换）

```
方向归一（切比雪夫箱） → 目标速度 = dir × max_speed / FIX_ONE
→ 加速度增量 clamp(target - v, ±max_accel) → 跳跃（优先）或重力（落地前截断）
→ 地面摩擦（接地 && 未加速 && 方向为零） → 速度钳制 / 饱和观测
→ world.probe(from, candidate) → Blocked 冻结 / Land 吸附 / Open{rise} 坡度判定
```

顺序不可换：先加速后摩擦会让「按 W 站着不动也掉速」；先跳跃后重力会让跳跃初速被同帧
重力吃掉；先位移后查几何会让权威进墙再回退。

### 3.2 公式与量纲（单位：`FIX_ONE = 1024` 子单位/世界单位）

| 量 | 默认值 | 语义 |
| --- | --- | --- |
| `max_speed` | `6 * 1024` | 每 tick 最大速度 |
| `max_accel` | `2 * 1024` | 每 tick 最大速度增量 |
| `friction` | `3/4` | 接地滑行的每 tick 保留比 |
| `jump_speed` | `4 * 1024` | 起跳初速 |
| `gravity` | `1024` | 每 tick 竖直速度增量 |
| `max_fall_speed` | `8 * 1024` | 下落速度钳制 |
| `max_step_rise` | `1024` | 单步可跨越的台阶高度 |
| `max_slope_basis_points` | `4500` | 可攀爬坡度上限（万分比） |
| `tolerance` | `1024` | 位置偏差容忍带 |
| `resync_threshold` | `4 * 1024` | 偏差重同步阈值 |
| `teleport_limit` | `12 * 1024` | 单帧位移上限（= 2 × 满速） |
| `max_lead_ticks` | `8` | 客户端 tick 超前窗口 |
| `max_fill_ticks` | `2` | 单次可补帧上限 |
| `max_saturation_streak` | `4` | 钳制连续帧容限 |

坡度判定用交叉相乘（`i128`），不除法不浮点：`rise * 10000 <= max_slope_basis_points * run`，
`rise <= 0`（下坡或平地）恒可通行，`rise > max_step_rise` 或 `run <= 0` 恒不可通行。

`MoveAuthPolicy::validate()` 把「不可用的策略」挡在构造期，包括 `teleport_limit <= max_speed`
（这样传送检测永远不会触发，等于死代码）、`tolerance > resync_threshold`（偏差永远先被
判为重同步）、`friction_num > friction_den`（不是摩擦而是加速）。

### 3.3 为什么饱和判定必须看**上一帧**速度

加速度增量是朝目标速度逼近的截断式 `clamp(target - v, ±max_accel)`，因此本帧速度**永远
不可能超过** `max_speed`——「速度被钳制」不会以 `v > max_speed` 的形式出现。真正的饱和
信号是：上一帧已经把速度顶在上限，而这一帧的意图仍在要求更多速度：

```
requested = speed(上一帧) + max_accel
saturated = accelerate && speed(本帧) >= max_speed && requested > max_speed
```

用本帧速度判饱和会让整条违反路径成为死分支（初版缺陷，测试 `sustained_acceleration_into_the_speed_cap_is_flagged`
直接暴露：阈值 4 时干净客户端 6 帧的 `peak_saturation_streak` 恒为 0）。改成看上一帧后，
从静止全速加速的曲线在 tick 3 达到 6144，tick 4 起每帧都在「顶着上限还要求加速」，
6 帧实测 `peak_saturation_streak = 3`。

### 3.4 几何由宿主提供，本 crate 不造地形

`trait MoveWorld { fn probe(&self, from: MoveVec, to: MoveVec) -> Surface }` 只回答一个问题：
「一步从 `from` 到 `to` 允不允许，途中的地板怎么变」。三种回答：

| 回答 | 权威处理 | 可能的违规 |
| --- | --- | --- |
| `Blocked` | 位置不动、速度清零 | `WallPass` |
| `Land { floor }` | 吸附到 `floor`、竖直速度清零、接地 | 无 |
| `Open { rise }` | 可攀爬则位移，否则冻结在原地 | `UnclimbableSlope` |

这是刻意的边界：地形、材质、碰撞网格属于世界系统，网络层不该知道也不该缓存它们。
mock 世界只存在于测试里（`Flat` / `Walled` / `Ramp`）。

## 4. 违规分类与策略

### 4.1 五种策略与选择理由

| 策略 | 含义 | 为什么 |
| --- | --- | --- |
| `Accept` | 接受，世界按积分结果移动 | 声明与权威在容忍带内一致 |
| `Flag` | 接受 + 记标记，不改变结果 | 被钳制行为已由上限兜住，无法作弊；但它是「客户端以为自己更快」的指纹，值得记 |
| `Correct` | 世界按**权威**位置移动，把真值回给客户端 | 意图合法、只是距离夸大：拒绝会惩罚正常玩家（延迟补偿后常见），完全接受又会被用来加速 |
| `Reject` | 整帧丢弃，权威不动 | 几何禁止的意图，一旦执行会把权威放进实体；重同步也无法「修复」一个不可能的位移 |
| `Resync` | 丢弃 + 发权威快照 + 清空剩余队列 | 双方已不共享因果史，继续逐帧纠正只会持续打补丁；快照是 O(1) 的收敛手段 |

### 4.2 十一类分类表（写死在 `Violation::policy`，测试逐项对照）

| 类 | 触发 | 策略 |
| --- | --- | --- |
| `Overspeed` | 偏差 > `tolerance` 且 ≤ `resync_threshold` | `Correct` |
| `WallPass` | 积分步被 `Blocked` 挡下 | `Reject` |
| `UnclimbableSlope` | 台阶过高或坡度比超限 | `Reject` |
| `SaturationAbuse` | 顶上限仍加速的连续帧数 > `max_saturation_streak` | `Flag` |
| `Teleport` | 单帧声明位移 > `teleport_limit` | `Resync` |
| `Frequency` | `tick > authoritative_tick + max_lead_ticks` | `Resync` |
| `GapTooLarge` | 缺帧数 > `max_fill_ticks` | `Resync` |
| `TickRollback` | `tick` 落后于下一期望 tick 且非重复 | `Resync` |
| `Divergence` | 偏差 > `resync_threshold` | `Resync` |
| `DuplicateTick` | `tick` 等于已提交的最后一帧 | `Reject` |
| `MalformedInput` | `declared_yaw` 越界 | `Reject` |

分类顺序写死且互斥：**传送 → 分叉 → 超速**（`if / else if / else if`）。传送是最强的声明
（单帧位移本身就是不可能），若只报分叉会丢掉具体病因；反过来一个既超速又分叉的帧报分叉，
因为纠正已经救不回来了。`MoveTickReport::violations()` 仍会把一帧上的多个标记聚合成掩码，
`ViolationMask::severity()` 取其中最高等级（`Resync > Reject > Correct > Flag > Accept`）。

### 4.3 一帧多标记时的处理

同一帧可以既 `SaturationAbuse`（诊断）又 `Overspeed`（纠正）：掩码聚合成一个
`MoveVerdict`，按最高等级执行（纠正），两个计数都各自 +1。这样诊断不丢，动作唯一。

## 5. 重同步与收敛

### 5.1 信号

```rust
pub struct ResyncSignal {
    pub client_tick: u64,      // 触发它的客户端 tick
    pub server_tick: u64,      // 触发时正在服务的 tick 槽（比 client_tick 小 1）
    pub authoritative: MoveState, // 客户端必须采纳的快照
}
```

触发即清空队列里剩下的帧（它们是从谎言预测出来的），并置 `resync_pending`，宿主用
`take_resync()` 取走（取走即消费，不会重复下发）。

### 5.2 基线重置（关键细节）

发出重同步的同时，校验器把**传送基线** `last_declared` 重置为权威位置。否则客户端采纳快照
后发出的第一帧会拿自己的旧（谎报）声明做差，于是「从谎言位置上返回」又被判一次传送，产生
第二次伪重同步。修好前 24 帧注入测试实测 `resyncs = 4`（每次注入产生两条），修好后为 2。

### 5.3 收敛界与实证

- **收敛界 = 1 tick**：客户端采纳快照后，下一帧的声明与权威的偏差为 0（≤ `tolerance`），
  因此 `converged_tick = resync_client_tick + 1`，`convergence_ticks() = 1`。
- **实测**（`a_resync_converges_within_one_tick_under_injected_violations`）：24 帧、
  每帧全速加速、在第 5 与第 13 帧把声明位置注入 +20000 的传送 →
  `resyncs = 2`、`violations(Teleport) = 2`、`converged_tick = Some(14)`、
  `convergence_ticks() = Some(1)`、末位置 `x = 141312`（= 干净预测 `honest_x(24)`）、
  `pending_len = 0`、`last_deviation = 0`、`converged() == true`。
- **权威从未采纳客户端的传送**：注入只污染「声明」，服务器自己的积分不中断，所以 24 帧后
  位置仍等于干净预测值——重同步不是「追上客户端」，而是「客户端回到服务器」。
- **重同步信号本身不算收敛证据**：`converged()` 在发出/取走信号后仍为 `false`，直到客户端
  下一帧真的落回容忍带。`one_oversized_frame_is_a_teleport_and_forces_a_resync` 逐条断言了
  这个三段状态（未取信号 → 取了但没新帧 → 收到干净帧）。

### 5.4 收敛定义

`converged_tick` 记在「重同步之后第一帧既不强制再次重同步、偏差又落回 `tolerance` 之内」的
帧上。刻意**不要求该帧零标记**：持续按住油门、顶着上限的客户端每帧都会被 `SaturationAbuse`
标记，但它的位置与服务器完全一致——收敛谈的是状态一致，不是「帧干净」。这条定义修掉了初版
「顶着上限跑的客户端永远不收敛」的缺陷。

## 6. 预算 fail-closed

| 层 | 默认上限 | 计量 | 拒绝判据 |
| --- | --- | --- | --- |
| `Frames` | 4 | 本 tick 收取的输入帧数 | `frames + 1 > max` |
| `InflightTicks` | 8 | 队列长度（**含**补帧） | `pending + fills + 1 > max` |
| `Bytes` | 512 | 本 tick 已收字节（每帧 65） | `bytes + 65 > max` |
| `Work` | 64 | 本 tick 已计 work（序列 2 + 积分 8 / 帧，补帧 2） | `work + cost > max` |

默认值下的容量：512 B / 65 B = **7 帧**，64 work / 10 = **6 帧**——所以默认预算实际由 work
先撞墙。四层都在 `submit` 内、队列插入之前检查；超限返回 `SubmitVerdict::BudgetRefused
{ tick, kind }`，**只**增加 `budget_rejects[kind]`，队列、各层用量、权威、tick 全部不动。

「减一即拒且账本不变」的证据：四个用例各把一层调到刚好装下 1 帧再提交第 2 帧，用
`fingerprint = (BudgetUsage, pending_len, authoritative, authoritative_tick, stats.queued)`
断言二元组逐字段相等：

| 用例 | 预算 | 第 2 帧结果 |
| --- | --- | --- |
| `the_frames_budget_minus_one_...` | `(1, 8, 512, 64)` | `BudgetRefused{Frames}` |
| `the_inflight_budget_minus_one_...` | `(4, 1, 512, 64)` | `BudgetRefused{InflightTicks}` |
| `the_bytes_budget_minus_one_...` | `(4, 8, 65, 64)` | `BudgetRefused{Bytes}` |
| `the_work_budget_minus_one_...` | `(4, 8, 512, 10)` | `BudgetRefused{Work}` |

补帧也要计费（`InflightTicks` 与 `Work` 都算），否则「狂跳 tick」能白拿队列深度与 CPU；
`the_inflight_budget_minus_one_...` 里 `(4, 2, ...)` 提交首帧 tick 3（需 2 个补帧 + 1 帧
= 3 > 2）即被拒，队列保持 0。

预算拒绝与违规计数分开：前者是「服务器满了」，后者是「客户端做错了」，混在一起会让产品侧
误判。

## 7. 确定性

- 无时钟、无随机、无浮点：全部 `i64`，乘除用 `i128` 中间量并「截断向零」；除法分母为 0
  返回 0 而非 panic。
- 无哈希容器：队列是 `BTreeMap<u64, PendingFrame>`，出队天然按客户端 tick 升序，**到达
  顺序无关**（`a_small_gap_is_filled_and_a_wide_one_resyncs` 断言出队序列恰为 `[1,2,3]`）。
- 平局规则写死：坡度用交叉相乘（无除法）、切比雪夫长度（无平方根）、
  `ViolationMask::severity` 按 `rank()` 取最大且 `rank` 全序、`iter` 按稠密索引升序。
- `two_runs_over_the_same_frames_are_identical` 用同一 10 帧序列（含一次纠正、一次传送、
  一次重同步）跑两遍，逐字段比较 `Vec<MoveTickReport>`、`MoveAuthStats`、`MoveState`、
  `authoritative_tick` —— 全部相等。

## 8. 诊断计数

| 类型 | 字段 | 用途 |
| --- | --- | --- |
| `MoveAuthStats` | `submitted` / `queued` / `simulated` / `filled` / `accepted` / `flagged` / `corrected` / `rejected` / `resyncs` | 生命周期漏斗：进来多少、排队多少、算多少、补多少、各类处置多少 |
| | `violations[11]`、`violation_total()` | 逐类违规（作弊指纹 / 丢包指纹） |
| | `budget_rejects[4]`、`budget_reject_total()` | 哪一层预算先撞墙（容量规划） |
| | `peak_inflight` / `peak_saturation_streak` / `peak_deviation` | 峰值（调参依据） |
| | `resync_tick` / `resync_client_tick` / `converged_tick` / `convergence_ticks()` | 重同步与收敛时延 |

`filled` 与 `accepted` 分开计：补帧不是客户端帧，`a_small_gap_...` 实测
`filled = 2 / accepted = 1 / simulated = 3`。

## 9. 测试与证据（真实输出）

| 命令 | 结果 |
| --- | --- |
| `cargo test -p prism_world_network --offline` | **187 passed; 0 failed**（基线 164，**+23**）；doc-tests **1 passed** |
| `cargo test -p prism_world_network --offline --features crypto` | **208 passed; 0 failed**；doc-tests 1 passed |
| `cargo test -p prism_world_network --offline --features std` | **191 passed; 0 failed**；doc-tests 1 passed |
| `cargo fmt -p prism_world_network -- --check` | 退出 0 |
| `cargo clippy -p prism_world_network --offline --all-targets` | 新增文件（`src/move_auth.rs`、`text/unit/move_auth_tests.rs`）**0 告警**；`server_mesh.rs` 既有 10 条非本轮引入 |

新增 23 个测试（`--list` 实测 `move_auth_tests::` 前缀），覆盖：策略/预算构造期拒绝、11 类
策略表逐项、干净客户端零违规、超速纠正、穿墙拒绝、不可攀爬坡拒绝、传送重同步、频率异常、
重复/回退 tick、畸形输入、缺帧补帧与大缺口、四层预算各减一、注入违规的重同步收敛、饱和标记、
跳跃整数轨迹、摩擦衰减、方向钳制、两遍确定性。

关键实证数字：

| 场景 | 实测 |
| --- | --- |
| 干净客户端 6 帧全速加速 | `x = 30720`、`v = 6144`、`peak_saturation_streak = 3`、违规 0 |
| 超速（声明 +3000） | 偏差 3000 → `Corrected`，权威停在 `18432`，`resyncs = 0` |
| 穿墙（墙在 3072） | 第 2 帧被挡，权威停在 `2048`、速度清零、`Rejected` |
| 不可攀爬坡（rise 1000 / run 2048） | `1000 × 10000 = 10,000,000 > 4500 × 2048 = 9,216,000` → 冻结在原地 |
| 传送（+20000 > 12288） | `Teleport` + 重同步，`server_tick = 2`（`client_tick = 3`） |
| 跳跃 | 初速 4096、每帧 -1024、顶点 `y = 10240`、第 9 帧落地 `y = 0` 且清竖直速度 |
| 摩擦（6144 起滑行） | `4608 → 3456 → 2592 → 1944 → 1458 → 1093 → … → 0` |
| 方向钳制（dir = 100000，`max_accel = 10⁶`） | 单帧速度恰为 `6144`，不是 `600000` |
| 重同步收敛（24 帧、2 次注入） | `resyncs = 2`、`convergence_ticks() = 1`、末位 `141312` |
| 饱和标记（阈值 2） | 第 6 帧 `Flagged`，`peak_saturation_streak = 3`；松油门后清零 |

## 10. 未覆盖边界（明确不声称的能力）

- **不做反作弊判定**：本模块只做「状态是否可能」的机械判定，不做行为识别（自瞄、宏、
  透视）。信誉/封禁属于产品侧。
- **不做延迟补偿与回滚重放**：没有历史快照环，`Correct` 只是把权威位置回给客户端，
  不回溯过去 tick 重算。
- **不造地形**：碰墙/坡度完全由宿主 `MoveWorld` 回调决定，本 crate 不含任何碰撞网格、
  高度图或材质查询。宿主回调若不是纯函数，确定性保证即失效（已在 trait 文档写明）。
- **只有单一胶囊体运动学**：无蹲/趴/滑铲/载具/游泳/爬梯等状态机；无斜坡上的速度投影
  （上坡不减速度，只判可不可攀）。
- **竖直方向不受速度上限约束**：`max_fall_speed` 单独钳制下落，不做空中操控限制。
- **朝向只校验范围**（`0..4096`），不做转身速率限制——那需要每帧朝向差预算，属于后续
  迭代（见 §12 易拓展性）。
- **不处理多人预测冲突**：两个客户端对同一实体的化解冲突属于 `session_driver` 的
  authority 域，本模块只做单连接输入校验。
- **补帧上限 2** 是保守值：高丢包链路（>20%）会频繁 `GapTooLarge` 触发重同步。放宽需要
  同时抬高 `InflightTicks` 与 `Work` 预算，或改成「短缺口补帧 + 长缺口重同步」的自适应
  策略（`PLANNED`）。

## 11. 决策记录

| 决策点 | 选择 | 理由 |
| --- | --- | --- |
| 超速 | **纠正**而非拒绝 | 延迟补偿后「声明比权威远一点」是正常现象，拒绝会误伤正常玩家；但完全接受等于允许加速 |
| 穿墙 / 不可攀爬 | **整帧拒绝** | 几何禁止的意图一旦执行会让权威进实体；重同步也修不好「不可能的位移」 |
| 饱和 | **只标记** | 钳制已经把移动限制在上限内，无法作弊；标记是「客户端以为自己更快」的指纹 |
| 传送 vs 分叉 | 传送优先 | 单帧位移是更强的声明，报「分叉」会丢掉病因 |
| 缺帧 | **补帧**而非拒绝，但窗口封顶 | 丢包是常态；无界缺口等于允许索取任意模拟时间（时间加速） |
| 频率异常 | 重同步（非拒绝） | 超前是对端时钟跑快的证据，快照能把整条时间轴拉回 |
| 重同步后 | **重置传送基线** | 不重置会让客户端「从谎言位置返回」再被判一次传送，产生伪重同步（实测 4 次 vs 2 次） |
| 收敛判据 | 状态一致，不要求零标记 | 顶着油门跑的客户端每帧都被标记但位置完全一致；要求零标记会让它永不收敛 |
| 预算 | 四层独立、先于变更、拒绝零改动 | fail-closed；预算拒绝与违规计数分离，避免「服务器满」被误判为「客户端作弊」 |
| 几何 | 宿主回调 | 网络层不该知道地形；保持 crate 无假设、可测（mock 世界只在测试里） |
| 定点 | `FIX_ONE = 1024` | 能被 2/4/8/16 整除，默认摩擦分母精确；无浮点即无平台差异 |

## 12. 多维质量评估

| 维度 | 现状 | 依据 / 取舍 |
| --- | --- | --- |
| 性能 | 满足 | 每帧 O(1)：`BTreeMap` 插入 + 一次积分 + 一次回调；无分配（除 `simulate_tick` 的报告 `Vec`，容量按队列长度预留）；预算在入口 fail-closed，恶意输入无法把成本放大 |
| 效果 | 满足 | 23 个测试逐条对照手算定点表；收敛界 1 tick 有实证；权威永不采纳客户端声明 |
| 易用性 | 满足 | `MoveAuthPolicy`/`MoveAuthBudget` 全 `pub` 字段 + `..DEFAULT` 派生，构造只有 3 参数；`submit`/`simulate_tick` 两个动词；crate 级 doctest 可跑 |
| 易维护性 | 满足 | 单文件单职责；`step` 九步固定顺序；注释讲 why（斜率交叉相乘、饱和看上一帧、基线重置）；无 `unsafe`、零 `unwrap` |
| 易拓展性 | 部分 | 策略/预算可派生、世界可插拔、违规表可加类（`COUNT` + `index` + `policy` 三处同步，测试会失败提醒）。**未覆盖**：朝向转身速率、蹲/趴状态机、载具、斜坡速度投影——都需要新的每帧预算维度（`PLANNED`） |
| 易迭代性 | 满足 | 只增不改：既有 164 个测试全绿，既有公开 API 语义未动；版本变更见 `docs/version/v0.1.0.md` |
| 健壮性 | 满足 | 全部 `Result`，构造期校验策略与预算；除法分母 0 返回 0；`i64::MIN` 取绝对值不 panic；拒绝路径零状态改动；预算与违规分账 |
| 安全 | 满足 | 服务器权威、输入全范围校验、无 `unsafe`、无浮点、无时钟依赖（重放/时间加速由 tick 序列闸门兜住）；**未覆盖**：不防「多个合法帧组合出的长期漂移」（无信誉系统） |

### 12.1 关键取舍

- **偏向效果与健壮性，牺牲一点易用性**：`MoveWorld` 必须由宿主实现（而不是内置平面世界），
  换来的是网络层不引入地形假设、测试可完全 mock。宿主忘实现时是编译错误，不是运行期静默。
- **偏向确定性，牺牲「平滑」**：全整数定点、截断向零，摩擦与加速度都有量化误差；换来逐位
  可复现与跨平台一致。渲染侧的插值属于表现层，不在本层。
- **偏向 fail-closed，牺牲吞吐**：补帧上限 2、预算按 work 撞墙（默认 6 帧/tick）。高丢包
  链路会更多重同步，但永远不会被一个连接拖垮一个 tick。
- **已知未覆盖项**：见 §10；后续迭代计划（`PLANNED`）：朝向转身速率预算、自适应补帧策略、
  历史快照环以支持延迟补偿回滚。
