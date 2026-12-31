# 发送端拥塞控制与速率自适应（`src/congestion.rs`）

适用引擎：`prism_world_network` v0.1.0（`edition = "2024"`，`no_std` + `alloc`）。
状态：**SHIPPED**（`prism_world_network_congestion_tests` 22 例，本文全部数字均为实跑值）。

本文件记录 `pkg/prism_world_network/src/congestion.rs` 的控制律、默认参数、状态机、
RTT 平滑、确定性重放口径，以及它与既有带宽预算（`src/bandwidth.rs`）的**唯一接线点**。
实现不引入新 crate、不用浮点、不用 `HashMap` 迭代、不读时钟。

## 1. 问题与边界

既有复制层已经有一层**静态**上限：`ReplicationBudget::max_tick_bytes`（默认 16384 B）
被 `select()` 当作每 tick 的硬天花板。它是策略（"我们愿意发多少"），不是反馈（"链路现在
能承受多少"）。真实链路拥塞时丢包率与 RTT 会上升，而预算不会因此下降；恢复之后也不会
回升。结果是两种失效：拥塞期继续按满预算发送（放大排队与时延），或为了让最坏情况安全
而把上限长期调低（正常时吞吐被人为压低）。

本模块补的是**反馈环**，且只做三件事：

1. 吃每 tick 的观测（发送数、丢失数、是否超时、RTT 样本），维护拥塞窗口；
2. 用 `allowance_bytes()` 把既有预算**收窄**；
3. 全部状态转移可重放——同一观测序列两次运行逐位相同。

**不做**的事：不重写 `bandwidth.rs` 的任何语义；不改编码器、分片、`session_driver` 的
单帧顺序；不接管重传（重传仍是驱动层的既有逻辑）；不做 pacing（窗口是本 tick 的字节
额度，不是发送速率曲线）。

## 2. 控制律

### 2.1 状态

| 字段 | 含义 | 初值 |
| --- | --- | --- |
| `window_bytes` | 拥塞窗口（本 tick 允许花掉的字节） | `initial_window_bytes` = 4096 |
| `ssthresh_bytes` | 慢启动/拥塞避免的分界 | `max_window_bytes` = 65536 |
| `srtt_nanos` | 平滑 RTT（`Option`：无样本时 `None`） | `None` |
| `rttvar_nanos` | RTT 偏差 | 0 |
| `rto_nanos` | 重传超时 | `initial_rto_nanos` = 1 s |
| `rounds` | 观测轮数 | 0 |
| `loss_events` / `timeouts` | 诊断计数 | 0 |
| `samples` | 有界 RTT 样本环（`max_samples` = 64） | 空 |

阶段**派生**而非存储：`phase = window < ssthresh ? SlowStart : CongestionAvoidance`。
这样"阶段"永远不可能与窗口/阈值不一致，省掉了一整类状态不一致缺陷。

### 2.2 慢启动

每轮 `window += mss * delivered`，`delivered = sent - lost`。
`mss = DEFAULT_MSS_BYTES = 1024`，所以每确认一个包窗口涨一个 MSS —— 这就是"每 RTT 翻倍"
的整数写法：只有当整窗都被确认时增长量才等于窗口。

实跑（每轮确认整个窗口）：

```
start 4096
slow_start sent  4 -> window  8192   phase slow_start
slow_start sent  8 -> window 16384   phase slow_start
slow_start sent 16 -> window 32768   phase slow_start
slow_start sent 32 -> window 65536   phase congestion_avoidance   ← 撞上 max_window 且等于 ssthresh
```

### 2.3 拥塞避免

`increment = max(1, mss * min(window, mss * delivered) / window)`。

两处 `min` 都是刻意的：`min(window, ...)` 表示**一次观测最多确认一个窗口**（防止一次
批量确认把窗口推上天，等价于 RFC 3465 的 ABC 上界）；`max(1, ...)` 保证只要有一个包
被确认，窗口至少涨 1 字节，不会因整数截断永远停住（无浮点的加性增长必须显式处理这个
下界）。

### 2.4 丢包（乘性缩减）

`window = ssthresh = max(floor, window * beta_per_mille / 1000)`，`beta_per_mille = 700`
（即 ×0.7）。**每轮只砍一次**：一轮里丢 1 个包和丢 15 个包效果相同——这是"一个 RTT 内
的丢失属于同一次拥塞事件"的整数近似；按丢包个数连乘会在一轮内把窗口砍到 floor，恢复
代价远大于真实链路。

实跑：

```
loss 65536 -> window 45875  ssthresh 45875   (65536*700/1000 = 45875.2 → 45875)
```

### 2.5 超时（重得多）

`window = floor`，`ssthresh = max(floor, window*β/1000)`，`rto = min(max(rto*2, min_rto), max_rto)`。
超时说明"连一个确认都没回来"，与"部分丢失"不是一个量级，所以退回慢启动起点而不是
×0.7。实跑：

```
timeout 48947 -> window 1024 (floor) ssthresh 34262 rto 2000000000 (1s→2s) phase slow_start
```

### 2.6 恢复

从 `window = floor = max(mss, MIN_TICK_BYTES) = max(1024, 55) = 1024` 起：
`ssthresh = 45875` 之前是慢启动（每轮翻倍），之后转入拥塞避免（每轮 +约 1 MSS²/window）：

```
recovery sent 45 -> 46899 (ssthresh 45875, congestion_avoidance)   +1024
recovery sent 46 -> 47923                                          +1024
recovery sent 47 -> 48947                                          +1024
```

### 2.7 边界

每轮结束统一 `window = window.min(max_window_bytes).max(floor)`。
`floor = max(mss, MIN_TICK_BYTES)` 是为了让"收窄后的预算"仍然**合法**：
`ReplicationBudget::validate()` 要求 `max_tick_bytes >= MIN_TICK_BYTES = 55`，若窗口能
掉到 0 或 1，收窄就会产出一个永远无法通过校验的预算。

## 3. RTT 平滑（整数 SRTT/RTTVAR）

首样本：`srtt = r`、`rttvar = r / 2`；此后**先** `rttvar = (3*rttvar + |srtt-r|) / 4`
（用旧的 `srtt`）**再** `srtt = (7*srtt + r) / 8`；最后 `rto = clamp(srtt + 4*rttvar, min_rto, max_rto)`，
`min_rto = 10 ms`、`max_rto = 60 s`（`G` 项折进 `min_rto`，少一个可配维度）。

顺序很重要：先更新 `rttvar` 才能让它反映"上一个估计的误差"，与 RFC 6298 一致；反过来写
会让偏差跟着均值一起漂移，超时估计偏乐观。

实跑（样本 100ms → 150ms → 120ms → 400ms）：

```
srtt 100000000 -> srtt 100000000 var  50000000 rto 300000000
srtt 150000000 -> srtt 106250000 var  50000000 rto 306250000
srtt 120000000 -> srtt 107968750 var  40937500 rto 271718750
srtt 400000000 -> srtt 144472656 var 103710937 rto 559316404
```

验证整数算法：第三行 `rttvar = (3*50_000_000 + |106_250_000-120_000_000|)/4 = (150_000_000+13_750_000)/4 = 40_937_500`，
`srtt = (7*106_250_000 + 120_000_000)/8 = 863_750_000/8 = 107_968_750`，`rto = 107_968_750 + 4*40_937_500 = 271_718_750`。
截断而非四舍五入：确定性要求"同一输入序列逐位相同"，截断是最便宜的可重放选择。

## 4. 确定性

三条硬约束：

1. **无浮点**：所有窗口/时间都是整数，宽度不足处用 `u128` 中间量（`scaled_window`）。
2. **无隐式状态**：不读时钟、不读 `HashMap` 迭代序、不依赖 `usize` 的位宽（窗口一律
   `usize` 且校验上界 ≤ `MAX_TRANSPORT_PAYLOAD`）。
3. **可重放签名**：`signature()` 是 FNV-1a（`state *= 0x0000_0100_0000_01B3` 后逐字节
   little-endian 混入），覆盖 `window / ssthresh / srtt(None→u64::MAX) / rttvar / rto /
   rounds / loss_events / timeouts / samples_seen` 与全部保留样本。两个控制器"状态相同"
   被定义成"签名相同"，测试与日志都能直接比对。

`text/unit/congestion_tests.rs::same_observation_sequence_replays_bit_identical` 用一个
16 步脚本（慢启动、拥塞避免、单丢包、带样本丢包、超时、恢复、纯 RTT）跑两遍，断言
`reports`、`snapshot`、`signature` 三者全等；再把一个 RTT 样本从 40 ms 改成 41 ms，
断言窗口轨迹**完全不变**、`srtt` 变化、签名变化——这条断言同时证明了"RTT 不参与窗口律"
和"样本真的进了状态"。

## 5. 接线点：只收窄，不放大

```rust
impl CongestionController {
    pub const fn allowance_bytes(&self) -> usize;                      // = window_bytes
    pub fn narrow_tick_bytes(&self, base: usize) -> usize;             // = min(base, allowance)
    pub fn narrow_replication_budget(
        &self, base: &ReplicationBudget,
    ) -> Result<ReplicationBudget, CongestionError>;
}
```

`narrow_replication_budget` 只改 `max_tick_bytes`，其余三维（`max_connections` /
`max_interest` / `max_pending`）原样拷贝，因此 `bandwidth.rs` 的语义一个字都没动：
`select()` 仍然以为自己在按静态预算贪心，只是那个预算被压小了。实跑：

```
base tick 16384      (ReplicationBudget::DEFAULT.max_tick_bytes())
allowance 7168       (慢启动两轮后 window = 7168)
narrowed tick 7168 conns 256 pending 512
```

**为什么不能让控制器放大预算**——三个理由，按严重度排序：

1. **两层上限的语义不对称**。`max_tick_bytes` 是**安全上限**（传输层放大防护、
   `MAX_TRANSPORT_PAYLOAD`、对端接收窗口都按它推导）。拥塞窗口是**运行时期望**，它可以
   在链路空闲时乐观增长，但它没有权限解除别人的安全上限——那等于让反馈环覆盖掉准入层
   的结论。`min()` 是唯一保持"上层永远不能比下层更宽松"这一不变量的组合方式。
2. **单侧估计不可用于放宽**。窗口只见证"本进程发出的字节与丢失数"，看不到对端处理能力、
   中间队列、其它租户的流量。当窗口 > 静态预算时，"哪个是对的"没有可判定答案；`min()`
   把不确定性折向保守一侧，代价只是暂时少发。
3. **fail-closed 的一致性**。既有代码的每一次拒绝都不动业务状态（hardening 文档的
   "拒绝路径只动诊断计数"）。若控制器能放大预算，"放大发现非法再回退"就会引入一条
   先改写后回滚的路径，与整层约定冲突。

收窄失败也是 fail-closed 的两种明确错误，绝不静默上调：
`NarrowedBelowMinimum{limit, minimum}`（收窄后 < `MIN_TICK_BYTES`，说明窗口 floor 配置
有误）与 `BaseBudget(ReplicationErrorRef)`（上游预算本身非法，先用 `validate()` 顶回去）。

## 6. 预算与错误

`CongestionConfig` 是单一配置载体（`DEFAULT` + `new` + 三个 `with_*`，全 `const fn`），
`validate()` 按固定顺序检查 12 个维度，先报的错优先：

| 维度 | 拒绝条件 | 错误 |
| --- | --- | --- |
| `mss_bytes` | `= 0` | `InvalidConfig` |
| `beta_per_mille` | `∉ 1..=999`（0 会让窗口死锁，1000 不是缩减） | `InvalidConfig` |
| `max_window_bytes` | `< window_floor()` | `InvalidConfig` |
| `initial_window_bytes` | `< window_floor()` 或 `> max_window_bytes` | `InvalidConfig` |
| `max_samples` | `= 0`（环形缓冲无容量） | `InvalidConfig` |
| `max_samples_per_observation` | `= 0` 或 `> max_samples` | `InvalidConfig` |
| `max_packets_per_observation` | `= 0` | `InvalidConfig` |
| `min_rto_nanos` / `max_rto_nanos` / `initial_rto_nanos` | `min = 0`、`min > max`、初值越界 | `InvalidConfig` |

观测侧（`observe`）的拒绝同样是 fail-closed，且**失败不改任何一个状态字节**：

| 拒绝条件 | 错误 |
| --- | --- |
| `lost > sent` | `InvalidObservation{field:"lost_packets"}` |
| `sent > max_packets_per_observation`（默认 4096） | `InvalidObservation` |
| 一次观测的样本数 > `max_samples_per_observation`（默认 1） | `SampleCapacityExceeded` |
| 样本 `= 0` 或 `> max_rto_nanos` | `InvalidObservation{field:"rtt_samples_nanos"}` |
| 什么证据都没有（`sent=0, lost=0, !timed_out, 样本空`） | `NoEvidence` |

实现手法是"先克隆、算完再换"：`let mut next = self.clone();` 在克隆体上跑完整轮，
只有全部成功才 `*self = next;`。这样拒绝路径**结构上**不可能改状态，不依赖"记得把
每个字段改回去"。

## 7. §12 八维评估

| 维度 | 现状 | 证据 / 取舍 |
| --- | --- | --- |
| 性能 | 满足 | 每 tick 一次 `observe`，固定工作量：校验 ≤ 4 次比较 + 至多 1 个样本；热路径**零分配**（唯一的 `Box` 在 `ReplicationErrorRef`，只在错误分支构造）；无锁、无 panic（`clamp` 一律写成 `.min().max()`，`checked_*` 用于所有加法）。 |
| 效果 | 满足 | 慢启动翻倍、拥塞避免 +1 MSS²/window、丢包 ×0.7、超时回 floor 均为实测（§2）；RTT 平滑逐位可验算（§3）。 |
| 易用性 | 满足 | `CongestionController::with_defaults()` 一行可用；`narrow_replication_budget` 直接吃既有预算，调用方不改其它类型；全部 pub 项有 `///`，模块有 `//!`，非平凡 API 带 `##` 说明段（示例是 `text` 图，按 §7.9 的"或"取 `##` 段分支，不新增 doctest）。 |
| 易维护性 | 满足 | 单一职责（一维反馈，不碰编码/分片/重传）；`no_std` + `alloc`；阶段派生而非存储；注释写"为什么"（如 `max(1, ...)` 的必要性）。 |
| 易拓展性 | 部分 | 控制律参数全可配；新增"pacing 曲线"可在 `allowance_bytes()` 处接入而不动状态机。**未覆盖**：多路径/多连接共享窗口（需把 `CongestionController` 变成每连接一个，当前是每控制器一个）。 |
| 易迭代性 | 满足 | 默认值集中为 `DEFAULT_*` 常量并在 §2/§6 成表；版本记录见 `docs/version/v0.1.0.md` 末段；无 wire 影响，可独立回滚。 |
| 健壮性 | 满足 | 全维度 `Result` + 12 维配置校验 + 5 类观测拒绝；拒绝不改状态；`NoEvidence` 显式拒绝"空观测"而不是当 0 丢包用（那会让窗口免费增长）。 |
| 安全 | 满足 | crate 级 `#![forbid(unsafe_code)]`；无新依赖；无输入反序列化（控制器只吃调用方给的整数）；`usize`↔`u32` 转换全部 `try_from`/`saturating`。 |

### 7.1 已记录取舍

- **整数截断而非四舍五入**：牺牲一点估计精度，换取"逐位可重放"（§4）。可接受，因为窗口
  的最终效果是"多一个 MSS 或少一个 MSS"，截断误差在 1 字节/轮量级。
- **每轮只砍一次**：牺牲"对突发丢包更激进的响应"，换取恢复时间不被一轮内的丢包个数
  惩罚（§2.4）。
- **不做 pacing**：窗口是字节额度而非速率，突发性由既有分片与限速层（`src/rate_limit.rs`）
  承担。这是分层决定，不是遗漏。

### 7.2 未覆盖项（PLANNED）

1. 多连接共享一个瓶颈时，每连接独立窗口会各自探测（无 ECND/公平性协调）。
2. 无显式拥塞通知（ECN）输入；`CongestionObservation` 目前只有丢包与超时两种信号。
3. 无带宽-delay product 估计（窗口只由丢包驱动；高 BDP 链路上会偏保守）。

## 8. 参数速查

| 参数 | 常量 | 默认 | 说明 |
| --- | --- | --- | --- |
| MSS | `DEFAULT_MSS_BYTES` | 1024 | 慢启动每确认包增长量 |
| 乘性缩减 | `DEFAULT_BETA_PER_MILLE` | 700 | ×0.7 |
| 初始窗口 | `DEFAULT_INITIAL_WINDOW_BYTES` | 4096 | 4 个 MSS |
| 窗口上限 | `DEFAULT_MAX_WINDOW_BYTES` | 65536 | 也是 `ssthresh` 初值 |
| 样本环 | `DEFAULT_MAX_SAMPLES` | 64 | 有界证据环 |
| 每轮样本 | `DEFAULT_MAX_SAMPLES_PER_OBSERVATION` | 1 | 一批多样本走 `with_rtt_samples` 需显式放宽 |
| 每轮包数 | `DEFAULT_MAX_PACKETS_PER_OBSERVATION` | 4096 | 观测合法性上限 |
| 初始 RTO | `DEFAULT_INITIAL_RTO_NANOS` | 1 s | |
| RTO 下限/上限 | `DEFAULT_MIN_RTO_NANOS` / `DEFAULT_MAX_RTO_NANOS` | 10 ms / 60 s | `G` 折进下限 |

## 9. 可执行证据

`pkg/prism_world_network/text/unit/congestion_tests.rs`（22 例，`#[path]` 挂载在
`src/congestion.rs` 内部，故 `use super::*;`）。覆盖：慢启动单包增长 / 整窗翻倍 / 阶段
切换点、拥塞避免的 `+1` 下界与 ABC 上界、丢包乘性缩减、一轮多丢只砍一次、超时回 floor
且 RTO 翻倍、恢复先慢启动后拥塞避免、RTT 平滑逐值、RTO 上下钳、16 步脚本两遍逐位相同 +
样本敏感性、拒绝观测不改状态（逐字段比对 + 签名）、观测包数上限、样本容量上限、样本环
淘汰、12 维配置逐一拒绝、β 越界、只收窄不放大、收窄失败两类错误、窗口 floor 让收窄后
预算仍然合法、窗口永不超过上限、空观测被 `NoEvidence` 拒绝。
