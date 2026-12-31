# 接收侧抖动缓冲（`src/jitter_buffer.rs`）

适用引擎：`prism_world_network` v0.1.0（`edition = "2024"`，`no_std` + `alloc`）。
状态：**SHIPPED**（`jitter_buffer_tests` 19 例，本文数字均为实跑值）。

本文件记录 `pkg/prism_world_network/src/jitter_buffer.rs` 的重排规则、可播放上界、
迟到包策略、三维 fail-closed 上限与确定性口径。实现不引入新 crate、不用浮点、
不用 `HashMap` 迭代、不读时钟（序列号由调用方给，播放时机由调用方按 tick 决定）。

## 1. 问题与边界

传输层（`src/transport_sim.rs`）证明了丢包/重复/乱序会发生，但接收侧此前只有
"按序列号把分片拼回一帧"的组装器（`ChunkAssembler`）：它解决的是**完整帧**的重组，
不解决**帧到播放**之间的抖动。一个乱序到达的帧如果直接播放，画面会倒退；如果永远等，
则一处空洞会拖死整条流。

抖动缓冲补的是这一段：按序列号持有乱序帧，只在**连续前缀**齐了之后才允许播放，
给调用方一个不会倒退、不会漏序的播放序列。

**不做**的事：不重传、不做时钟/超时驱动（谁在什么 tick 调用 `drain_playable` 由上层
决定）、不解析帧内容（`JitterFrame` 就是序号 + 字节）、不做自适应延迟（播放延迟由
调用方的 `skip_through` 与 drain 节奏表达）。

## 2. 数据结构

`BTreeMap<u64, Vec<u8>>` + 单调播放游标 `next_expected`。选 `BTreeMap` 而不是
`HashMap` 的理由是可重放：`pop_first()` / 迭代序都是按键有序的，永远不依赖哈希种子；
`no_std` 下 `alloc::collections::BTreeMap` 也可用。

| 字段 | 含义 |
| --- | --- |
| `slots` | 已缓冲但尚未播放的帧（键 = 序列号） |
| `next_expected` | 播放游标，也是"最老可接受序列号" |
| `bytes_used` | 已缓冲字节数（与 `slots` 同步维护，不遍历求和） |
| `terminal` | 游标已到 `u64::MAX`，序列空间耗尽 |
| `stats` | 诊断计数（见 §5） |
| `limits` | 三维容量上限 |

## 3. 规则

### 3.1 `push` 的判定顺序（全部在插入之前）

| 顺序 | 条件 | 结果 |
| --- | --- | --- |
| 1 | `bytes.is_empty()` | `Err(EmptyPayload)`，`rejected_empty += 1` |
| 2 | `terminal \|\| sequence < next_expected` | `Ok(Late{sequence, next_expected})`，`late += 1` |
| 3 | `sequence - next_expected >= max_span` | `Err(SequenceOutOfWindow{limit, distance})`，`rejected_span += 1` |
| 4 | 该序号已在 `slots` | `Ok(Duplicate{sequence})`，`duplicates += 1` |
| 5 | `slots.len() >= max_slots` | `Err(QueueFull{limit, requested: len+1})`，`rejected_full += 1` |
| 6 | `bytes_used + len > max_bytes` | `Err(ByteLimitExceeded{limit, requested})`，`rejected_bytes += 1` |
| 7 | 否则 | 插入，`accepted += 1`，返回 `Buffered{sequence, playable_len}` |

顺序本身就是规格，两个位置刻意如此：

- **迟到检查在容量检查之前**：一个迟到的包无论缓冲区多满都必须被判为 `Late`（丢弃并
  计数），而不是因为"队列满"报错——后者会让上层误以为可以重试，而迟到包重试永远不会成功。
- **重复检查在容量之前**：重复包不该消耗槽位预算，也不该因满而报 `QueueFull`。

`Late` **不是错误**：它是"丢弃并计数"的正常路径，用 `Ok(...)` 表达才不会诱导调用方
写 `unwrap_or` 吞掉诊断。

### 3.2 可播放上界

`playable_len()` = 从 `next_expected` 起连续存在的最长前缀长度；
`playable_upper_bound()` 给的是**上界值**（即第一个不可播放的序列号），不是长度。
它是"能把游标推到哪"的答案——长度会随空洞位置变化而让人误读，上界值不会。

实跑（16 B/帧，推入顺序 3,1,0,2,5,4,7,6）：

```
push 3 -> Buffered{3, playable 0}  bytes 16
push 1 -> Buffered{1, playable 0}  bytes 32
push 0 -> Buffered{0, playable 2}  bytes 48     ← 0,1 连续
push 2 -> Buffered{2, playable 4}  bytes 64
push 5 -> Buffered{5, playable 4}  bytes 80     ← 4 缺，5 不可播
push 4 -> Buffered{4, playable 6}  bytes 96
push 7 -> Buffered{7, playable 6}  bytes 112
push 6 -> Buffered{6, playable 8}  bytes 128
drain 8: first 0 last 7 cursor 8 bytes 0
```

**容量按整帧计入**：`bytes_used` 是 payload 字节数之和，不含每帧的 map 开销与
`Vec` 头。这是"调用方能算得出的量"；真实内存占用由 `max_slots` 兜底。

### 3.3 播放与游标单调

`drain_playable(&mut Vec<JitterFrame>) -> usize` 循环 `slots.remove(&next_expected)`
直到空洞，每次 `next_expected += 1`（用 `checked_add`，为 `None` 时置 `terminal`）。
游标**只增不减**是"已释放的下标不得复活"的全部实现：`push` 的第 2 条判定就是
`sequence < next_expected`。

`terminal` 是为了让这条不变量在序列空间末端也成立：没有它，`next_expected` 会在
`u64::MAX` 处溢出回绕（`wrapping_add`）或永久卡死（`saturating_add`），两者都会让
已经播放过的序号重新变成"可接受"。实跑：

```
late -> Late{sequence: 2, next_expected: 8}   playable 0    ← 播放过的 2 被丢弃，游标不回退
```

### 3.4 `skip_through`

调用方判定"这个空洞不值得等"时用它：`skip_through(through)` 丢弃 `[next_expected, through]`
内所有已缓冲帧、把游标推到 `through + 1`，返回跳过的序列数（含空洞本身）。实跑：

```
skip_through(9) -> 2  cursor 10  playable 0     ← 跳过 8（空洞）与 9
```

`through < next_expected` 时返回 0 且不改状态——回退不是"跳过"。

### 3.5 三维容量上限（fail-closed）

`JitterLimits{max_slots, max_bytes, max_span}`，`validate()` 按 `max_slots → max_bytes →
max_span` 顺序拒绝 0；`seq = 0` 的默认值来自 `DEFAULT`（256 槽 / 256 KiB / 1024 跨度）。

| 维度 | 默认 | 拒绝时的错误 |
| --- | --- | --- |
| 槽位 | 256 | `QueueFull{limit, requested}` |
| 缓冲字节 | 262144 | `ByteLimitExceeded{limit, requested}` |
| 序列跨度 | 1024 | `SequenceOutOfWindow{limit, distance}` |

`max_span` 是**必须**的第三维：只有槽位与字节上限时，一个 `sequence = u64::MAX - 10`
的包会占掉一个槽位，然后逼着上层要么永远等（空洞在 2^64 之外）要么 skip 掉整条流。
跨度上限让"离得太远的包"在插入前就被拒。实跑（`max_slots = 4`）：

```
full at 4: QueueFull{limit: 4, requested: 5}
stats: accepted 4, rejected_full 1, 其余 0
```

所有拒绝**不改业务状态**：`push` 的内存在任何分配之前检查，`bytes_used` 只在插入成功后
增加；拒绝只动 `stats` 的对应计数（与 hardening 文档"拒绝路径只动诊断计数"一致）。

## 4. 确定性

`signature()` 是 FNV-1a（`state *= 0x0000_0100_0000_01B3` 后逐字节 little-endian 混入），
覆盖 `next_expected / terminal / bytes_used / slots.len()` 与每个槽位的
（序号 + 长度 + 全部字节）。三件事保证可重放：

1. 不依赖哈希迭代序（`BTreeMap`，且签名按 `pop_first` 语义排序累加）。
2. 不读时钟、不读全局计数器。
3. `drain_playable` 是纯函数：给定同一 `slots` + 游标，输出与外来调用顺序无关。

`same_push_sequence_replays_bit_identical` 用 48 步 LCG 脚本（每 7 步 drain 一次）跑两遍，
断言 `(signature, 逐步签名序列, outcomes, stats)` 四元组全等，并额外断言脚本本身有效
（实跑 `accepted 19 / late 3 / duplicates 26 / rejected 0`，断言下界取 10 与 1，留足余量）。
`signature_is_sensitive_to_payload_content` 单独证明"内容进签名"：同序列、不同字节的两个
缓冲签名不同。

## 5. 诊断计数

`JitterStats`（全私有 + getter）：`accepted / played / duplicates / late / skipped /
rejected_full / rejected_bytes / rejected_span / rejected_empty`。

九项互不重叠：每个 `push` 恰好落进一类，`drain_playable` 只动 `played`，`skip_through`
只动 `skipped`。因此 `accepted == played + len()` 在任意时刻成立（`clear()` 除外，
它按定义丢弃未播放帧且不动 `accepted`——文档里写明了这一点）。

## 6. §12 八维评估

| 维度 | 现状 | 证据 / 取舍 |
| --- | --- | --- |
| 性能 | 满足 | `push` 为 O(log n) 插入 + O(1) 计数，热路径零额外分配（`Vec<u8>` 拷贝是唯一分配且是必要的所有权转移）；`drain_playable` 为 O(k log n)（k = 可播放数）；无锁、无 panic（无 `clamp`、无索引越界、`checked_add`）。 |
| 效果 | 满足 | 乱序重排与连续前缀由实测序列证明（§3.2）；迟到包丢弃且游标不回退（§3.3）；容量三维各自 fail-closed（§3.5）。 |
| 易用性 | 满足 | `JitterBuffer::with_defaults()` 一行可用；`push` 的返回值把"缓冲/重复/迟到"三分，调用方无需再查状态；错误枚举带精确的 `limit` / `requested` / `distance`。 |
| 易维护性 | 满足 | 单一职责（只管持有与释放，不管解码与重传）；`no_std` + `alloc`；`push` 的判定顺序在文档与代码注释里各写一遍（顺序即规格）。 |
| 易拓展性 | 部分 | 上限与游标策略可配。**未覆盖**：无可变播放延迟（VAD/自适应 buffer depth）、无按帧序号的 ACK 反馈回路——两者都能在 `skip_through` + `drain_playable` 之上实现而不改状态机。 |
| 易迭代性 | 满足 | 默认值集中为 `DEFAULT_*`；无 wire 影响（纯进程内结构）；`stats` 可观测，便于线上调参与回滚判断。 |
| 健壮性 | 满足 | 全路径 `Result`；拒绝不改业务状态；空 payload 显式拒绝（否则 `accepted == played + len()` 会被零长度帧污染）；`terminal` 处理 `u64` 末端回绕。 |
| 安全 | 满足 | `#![forbid(unsafe_code)]`；无新依赖；`len()` 用 `usize`，字节累加用 `saturating_add`；不接受任何外部反序列化输入。 |

### 6.1 已记录取舍

- **`Late` 用 `Ok` 而非 `Err`**：牺牲"调用方能在一处处理所有异常"，换取"迟到不是程序
  错误"这一语义（丢包乱序是网络常态；把它做成 `Err` 会诱导上层放弃整条流）。
- **字节只算 payload**：牺牲"内存占用可预测到字节"，换取"调用方能自己算出的量"；
  `max_slots` 才是内存的真实兜底。
- **不做自适应延迟**：缓冲深度由调用方的 drain 节奏决定，本模块不猜 tick 长度（读时钟是
  明确禁止项）。

### 6.2 未覆盖项（PLANNED）

1. 无按丢包率自动调整的播放延迟（需要上层给 tick 长度与到达统计）。
2. 无乱序到达时间的度量（只有计数，没有"迟到多少"的分布）。
3. `skip_through` 不做"跳过后追赶"的补偿（例如在后续 drain 中一次播多帧的节奏控制）。

## 7. 参数速查

| 参数 | 常量 / 构造 | 默认 | 说明 |
| --- | --- | --- | --- |
| 槽位上限 | `DEFAULT_MAX_SLOTS` | 256 | 同时在缓冲的最大帧数 |
| 字节上限 | `DEFAULT_MAX_BYTES` | 262144 | payload 字节之和上限 |
| 跨度上限 | `DEFAULT_MAX_SPAN` | 1024 | 允许领先游标的最大序列距离 |

## 8. 可执行证据

`pkg/prism_world_network/text/unit/jitter_buffer_tests.rs`（19 例，`#[path]` 挂载在
`src/jitter_buffer.rs` 内部，故 `use super::*;`）。覆盖：连续序列立即可播、乱序等待空洞
（含"填上头但仍有洞时上界仍为 1"）、drain 播放前缀并推进游标、迟到帧被丢弃且 `next_expected`
不回退、已释放序号再 push 仍被判迟到、重复帧计数、跨度边界（`max_span - 1` 接受、`max_span`
拒绝）、槽位上限拒绝、字节上限接受恰好等量与拒绝多一字节、字节计数随 drain 归零、三维
limits 逐一拒绝 0、空 payload 拒绝、`skip_through` 推进游标并返回跳过数、`skip_through`
不回退、可播放上界、`terminal` 末端、payload 被拷贝而非借用、48 步脚本两遍逐位相同、
内容敏感性。
