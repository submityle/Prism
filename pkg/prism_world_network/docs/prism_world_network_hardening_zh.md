# 世界网络层抗攻击硬化（重放 / 放大 / 限速 / 解析 / 连接预算）

本文件记录 `pkg/prism_world_network` 本轮新增的五类抗攻击约束：握手的抗重放窗口
（`src/psk_handshake.rs`）、响应放大防护（`src/amplification.rs`）、限速与公平
（`src/rate_limit.rs`）、连接与装配预算（`src/admission.rs`），以及把三者串起来的
复制防火墙门面（`src/firewall.rs`）；解析硬化落在既有 `src/wire.rs`。
既有复制路径（版本门、分片装配、幂等、fail-closed）**未改动**：本轮只在其外圈加
约束，不重造 `delta_common.rs` 的分片骨架。

实现只依赖 `alloc`，不引入新 crate，不读时钟、不取随机、不起线程；所有「时间」都是
显式 tick / epoch 计数，因此每条结论都可逐位复现。

## 1. 敌人模型与总约束

| 攻击面 | 约束 | 落地模块 |
| --- | --- | --- |
| 抓包重放握手 | 1 小时内的任意一条 hello 重放必被拒 | `HandshakeReplayGuard` / `HandshakeAcceptor` |
| 小请求放大响应 | 响应字节 ≤ 请求字节 × 类别倍率，且有 burst / tick 双层天花板 | `AmplificationGuard` |
| 单流打满饿死他人 | 每连接上限 + 全局上限，静态均分保证任何已注册流不被饿死 | `RateLimiter` |
| 畸形长度字段 | 所有长度/计数在**分配前** checked 校验，非法输入返错且不改状态 | `wire.rs` reader |
| 资源耗尽 | 连接数 / 在飞分片 / 每连接待装配字节 / 全局装配字节四级 fail-closed | `AssemblyLedger` |

四条硬性实现纪律：生产代码无 `unwrap/expect/panic!/todo!/println!/unsafe`；拒绝路径
只动诊断计数、不动业务状态；所有上限检查都发生在**任何分配之前**；每次拒绝都有分类
计数，产品侧可据此定位。

## 2. 握手抗重放（`src/psk_handshake.rs`）

### 2.1 线上格式变更（v1 → v2）

hello 增加 `epoch` 字段，长度 85 → **93** 字节：

| 偏移 | 长度 | 字段 |
| --- | --- | --- |
| 0 | 4 | magic `PWH1` |
| 4 | 1 | version（`HELLO_VERSION = 2`） |
| 5 | 16 | `session_id`（u128 LE） |
| 21 | 8 | `epoch`（u64 LE） |
| 29 | 32 | `nonce` |
| 61 | 32 | HMAC tag |

`HELLO_VERSION` 从 1 升到 2，旧格式一律 `HandshakeError::UnsupportedVersion(1)`——
这是**故意**的硬切：v1 hello 没有 epoch，无法判断新鲜度，放行它等于绕过整个重放窗口。

### 2.2 窗口语义

| 常量 | 值 | 含义 |
| --- | --- | --- |
| `HANDSHAKE_EPOCH_TICKS_PER_SECOND` | 1 | 1 tick = 1 epoch（秒由宿主换算，本 crate 不取时间） |
| `HANDSHAKE_FRESHNESS_PAST_EPOCHS` | 300 | 接受的过去偏移上限 |
| `HANDSHAKE_FRESHNESS_FUTURE_EPOCHS` | 300 | 接受的未来偏移上限（吸收时钟漂移） |
| `HANDSHAKE_NONCE_WINDOW_EPOCHS` | 3600 | 重放窗口：1 小时 |
| `HANDSHAKE_MAX_REMEMBERED_NONCES` | 8192 | nonce 记忆容量上界 |

判定规则（`freshness(observed, current)`，闭区间）：

- `observed + PAST < current` → `ReplayTooOld { observed, current }`
- `observed > current + FUTURE` → `ReplayTooNew { observed, current }`
- 否则新鲜，再查 nonce 缓存：

nonce 缓存是 `BTreeMap<epoch, Vec<[u8; 32]>>`，**以 nonce 为键跨 epoch 查找**。因此
「同一 nonce 换一个更早/更新的 epoch 重放」依然是 `ReplayDetected { first_seen }`，
而不是被当成新握手。

检查顺序固定为 **HMAC → 新鲜度 → nonce 查重 → 容量**。认证在最前，未认证流量既污染
不了 nonce 缓存，也偷不到计数（有测试 `unauthenticated_hellos_cannot_poison_the_nonce_cache`
断言伪造 hello 三次后 `remembered_nonces() == 0`、`presented() == 0`）。

### 2.3 无缝隙不变式

剪枝规则曾写错并已修正，这是本切片找到的一个**真实漏洞**：旧实现按
`horizon = current - NONCE_WINDOW_EPOCHS` 剪枝，而 `saturating_sub` 在
`current < 3600` 时把 horizon 饱和成 0，于是 epoch 0 的桶在 `current = 1` 时就被删掉；
而 epoch 0 的 hello 在 `current <= 300` 时仍然「新鲜」，重放因此会被当成全新握手接受。

正确规则是「只有当携带该 epoch 的 hello 已不可能通过新鲜度检查时才剪枝」：

```rust
let horizon = self.epoch.saturating_sub(HANDSHAKE_FRESHNESS_PAST_EPOCHS);
if epoch >= horizon { break; }
```

不变式：**任何仍然新鲜的 hello，其 nonce 一定还在缓存里**。模块顶部用编译期断言锁死
前提 `PAST + FUTURE <= NONCE_WINDOW`，测试
`nonce_memory_expires_but_the_stale_hello_stays_rejected` 从两个方向验证接缝：
`current = 300` 时 epoch 0 仍被记忆且重放判 `ReplayDetected`；`current = 301` 时条目被剪
（`pruned_nonces() == 1`）且同一条 hello 改判 `ReplayTooOld`。

### 2.4 可观测计数

`ReplayStats`：`accepted`、`rejected_too_old`、`rejected_too_new`、`rejected_replay`、
`rejected_cache_full`、`pruned_nonces`，另有 `presented()`（= 六项之和）与 `rejected()`。

### 2.5 实测数字

`every_capture_from_the_last_hour_is_rejected_on_replay` 扫 `offset ∈ [0, 3600]`，
每条抓包先按真实 hello 送一次、再原样重放一次：

| 指标 | 实测 |
| --- | --- |
| 呈现的 hello 总数 | 3902 |
| 窗口内首次接受 | 301（offset 0..=300） |
| 过旧拒绝 | 3300（offset 301..=3600） |
| 重复 nonce 拒绝（重放） | 301 |
| 拒绝总数 | 3601 |

配平：3902 = 301（接受）+ 3300（过旧）+ 301（重放），而 3601 = 3300 + 301 正是
`rejected()`。也就是说**1 小时内的任意一条抓包重放 100% 被拒**：新鲜的抓包被判
`ReplayDetected`，过期的抓包被判 `ReplayTooOld`，两条路径都不放行。

乱序/漂移用例 `reordered_and_drifting_hellos_inside_the_window_are_not_falsely_rejected`
按 `+120 / -250 / +40 / -100 / 0 / +299 / -300` 顺序提交 7 条 hello，全部接受，
`rejected() == 0`：窗口边界的乱序不会误拒。

## 3. 放大防护（`src/amplification.rs`）

### 3.1 三类响应与默认策略

| 类别 | 默认倍率 | burst 天花板 | tick 天花板 |
| --- | --- | --- | --- |
| `Resync` | 32 : 1 | 8 KiB | 64 KiB |
| `ChunkRetransmit` | 8 : 1 | 2 KiB | 32 KiB |
| `AoiFullSnapshot` | 16 : 1 | 8 KiB | 64 KiB |

`credit_for(inbound)` = `inbound * numerator / denominator`（u128 中间量，饱和到
`usize::MAX`）。可用额度 = `min(credit, burst 剩余, tick 剩余)`。

**credit 必须按类别记账**。这是本切片修正的第二个真实缺陷：初版把 `inbound_bytes`
记在连接级，于是 100 字节的 resync 请求会同时给 resync / retransmit / snapshot
各记 3200 字节额度，有效倍率变成 3×。现在 `inbound_bytes: [u64; COUNT]`，
`note_request(class, n)` 只给该类别加账，`headroom` 只读本类别的入账。

### 3.2 超限策略：整体拒绝（不截断）

超限返回 `AmplificationError::Refused { class, attempted, allowed, reason }`，
`reason ∈ {Credit, Burst, TickCeiling}`（判定优先级也是这个顺序），并且**拒绝不消耗
credit**——下一 tick 对端用自己的流量重新挣额度即可重试。

选「拒绝」而不是「截断成允许的前 N 字节」的理由：一个 delta body 是整体校验的
（长度、CRC、分片索引都在 body 内），截断后客户端拿到的是一条**语法非法**的消息，
还得再切一条新的消息；拒绝则是干净的显式错误，调用方据此走 resync 或延后。

### 3.3 实测数字

| 场景 | 实测 |
| --- | --- |
| 100 B resync 请求 → 额度 | 3200 B（倍率 32.00，`peak_ratio_basis_points() == 320_000`） |
| 申请 3200 B | 通过 |
| 再申请 1 B | `Refused { attempted: 1, allowed: 0, reason: Credit }` |
| 直接申请 3201 B | `Refused { attempted: 3201, allowed: 3200, reason: Credit }` |
| 分母不变、分子改 31（倍率减一） | 同样的 3200 B 被拒，`allowed: 3100` |
| burst 1024 / 1025 | 1024 通过、1025 `reason: Burst` |
| tick 用尽 4096 | `reason: TickCeiling`，`begin_tick` 后恢复 |

「倍率减一即拒」的两个方向都写了：同一响应在 `32:1` 下通过、在 `31:1` 下被拒；
以及 `credit` 恰好用尽后再加 1 字节被拒。

## 4. 限速与公平（`src/rate_limit.rs`）

### 4.1 三维配额与两级上限

`TickQuota { bytes, frames, chunks }` 三个维度同时约束；策略 = 每连接 + 全局：

| 层级 | bytes / tick | frames / tick | chunks / tick |
| --- | --- | --- | --- |
| 每连接（默认） | 16 KiB | 64 | 32 |
| 全局（默认） | 4 MiB | 16384 | 8192 |

每连接的实际上限是 `min(per_connection, global / n)`，`n` = 已注册连接数（静态均分，
不按先到先得）。这样任何单个流最多拿走 `1/n` 的全局额度，且各维度都 `.max(1)`，
满员时不会算出 0 额度把所有人锁死。

### 4.2 超限策略：丢弃（`OVER_LIMIT_ACTION = OverLimitAction::Drop`）

理由：复制是**状态式**的，每个 tick 都从 published baseline 重新规划，排队帧等到能发
的时候内容已经过期；排队还会把「每 tick 字节上限」退化成无界内存。所以超限直接丢弃，
并置 `requires_resync()`，要求调用方 `mark_unknown()` → 走受放大预算约束的 resync 恢复
一致性。丢一个过期帧的代价，比排队一个必然作废的帧小得多。

### 4.3 实测数字（恶意流不饿死他人）

20 个 tick，A 每 tick 连续申请 256 B 直到被拒，B 每 tick 申请 100 B：

| 指标 | 实测 |
| --- | --- |
| B 成功推进的 tick 数 | 20 / 20 |
| B 被拒次数 | 0 |
| A 每 tick 获批量 | 4 帧 = 1024 B（= 每连接上限） |
| A 每 tick 被拒 | 1 次，20 tick 共 20 次 |
| `dropped_connection(Bytes)` | 20 |

全局维度另有实测：4 个连接各恰好填满均分额度（1024 B / 8 帧 / 4 片）后
`tick_usage() == (4096, 32, 16)` 恰好等于全局上限，一个字节都不越界
（`dropped_global(Bytes) == 0`，40 次拒绝全部记在每连接维度）。

### 4.4 已知限制

在静态均分下 `n * (global / n) <= global` 恒成立，因此
`RateLimitError::GlobalLimit` **不可达**：全局上限作为不变量被守住，但它不会成为
拒绝原因。若将来改成动态分配（例如按需求配额），这条路径才会被触发。测试因此只断言
「`tick_usage()` 永不超全局 + `dropped_global == 0`」。

## 5. 解析硬化（`src/wire.rs`）

### 5.1 变化的点

- 新增 `FrameDecoderError::TruncatedHeader { available }`：头不完整是独立错误，不再和
  「缓冲区上限」混在一起。
- 所有 `bytes[a..b].try_into().unwrap()` 换成 checked reader：`read_bytes::<N>(bytes, at)`
  （`checked_add` + `get`）、`read_u32_le`、`read_u64_le`、`read_u128_le`、
  `read_i64_le`、`header_u32`。生产路径的 `unwrap` 已清零。
- 校验顺序不变且**全部先于状态变更**：总长 → magic → version → sequence（0 与
  `u64::MAX` 拒绝）→ kind → `length > MAX_PAYLOAD` → `checked_add` → 实际长度相等 →
  按 kind 分派。

### 5.2 边界矩阵（帧类型 × 字段）

`text/unit/wire_boundary_tests.rs` 手工拼帧，对每个字段取 `0 / 1 / max-1 / max / max+1`
（矩阵共 32 条）：

| 字段 | 取值 | 结果 |
| --- | --- | --- |
| magic | 任意一位翻转 | `InvalidMagic` |
| total len | 33（`HEADER_BYTES-1`） | `UnexpectedEof` |
| version | 0 / 2 / 255 | `UnsupportedVersion(v)` |
| sequence | 0、`u64::MAX` | `InvalidSequence`；`u64::MAX-1` 合法 |
| kind | 0 / 7 / 255 | `InvalidMessageKind(k)` |
| length | `MAX_PAYLOAD` | `InvalidLength`（payload 不匹配） |
| length | `MAX_PAYLOAD+1`、`u32::MAX` | `PayloadTooLarge` |
| length | 15 / 17 / 尾部多 1 字节 | `InvalidLength` |
| ACK | payload 空 / 非空 | 空合法，非空 `InvalidLength` |
| UNSUBSCRIBE | payload 16 / 15 | 16 合法，15 `InvalidLength` |
| SUBSCRIBE | payload 80 / 79 | 80 合法，79 `InvalidLength` |
| DELTA | payload 24 / 25 | 24 `InvalidLength`，25 `Persistence(_)` |
| RESIDENCY | payload 空 / 1 | `Residency(_)` |
| SCENE_TREE | payload 空 / 1 | `SceneTree(_)` |

流式解码器：`ByteFrameDecoder::new` 拒绝 `HEADER_BYTES-1` 与
`HEADER_BYTES+MAX_PAYLOAD+1`（`InvalidMaxFrameBytes`）。

### 5.3 状态指纹

非法输入**不改状态**用 `buffered_len()` 断言：

| 输入 | 错误 | 拒绝后 `buffered_len()` |
| --- | --- | --- |
| magic 冲突的 2 字节 | `InvalidMagic` | 2（原位保留，等更多字节再判） |
| 声明 51 字节、limit 50 | `FrameTooLarge { frame_bytes: 51, limit: 50 }` | 0 |
| version 9 的合法头 | `UnsupportedVersion(9)` | 0 |

另外，逐字节 push 能解出完整帧（证明跨 chunk 重组不丢字节），整个矩阵跑两遍
`format!("{:?}")` 逐位相同。

## 6. 连接与装配预算（`src/admission.rs`）

四级上限，全部在**任何分配之前** fail-closed：

| 级别 | `ConnectionBudgetKind` | 默认 | 绝对天花板 |
| --- | --- | --- | --- |
| 连接数 | `Connections` | 256 | 4096 |
| 每连接在飞分片 | `InflightChunks` | 512 | 65536 |
| 每连接待装配字节 | `ConnectionAssemblyBytes` | 128 KiB | 16 MiB |
| 全局装配字节 | `GlobalAssemblyBytes` | 32 MiB | 1 GiB |

`AssemblyLedger` 的 `register` / `reserve_chunk` 都是「先查全部相关上限，全部通过才变更
状态」；拒绝返回 `AdmissionError::Rejected { kind, limit, requested }`。
`ConnectionBudget::validate()` 拒绝 0 值，也拒绝「每连接上限 > 全局上限」这种自相矛盾的
配置（否则每连接上限永远不可达）。

实测（budget = `new(2, 3, 100, 150)`）：

| 级别 | 触达方式 | 结果 |
| --- | --- | --- |
| 连接数 | 注册第 3 个连接 | `Rejected { Connections, limit: 2, requested: 3 }` |
| 在飞分片 | A 已有 3 片再预留 | `Rejected { InflightChunks, limit: 3, requested: 4 }`，`rejected_chunks() == 1` |
| 每连接字节 | A 已 99 B 再要 2 B | `Rejected { ConnectionAssemblyBytes, limit: 100, requested: 101 }`；只要 1 B 恰好通过 |
| 全局字节 | 100 + 50 已满再要 1 B | `Rejected { GlobalAssemblyBytes, limit: 150, requested: 151 }` |

每个级别的「减一即拒」都配了状态指纹断言：拒绝后
`(len, global_bytes, 每连接 (chunks, bytes), reserved_chunks, reserved_bytes)` 与拒绝前
完全一致（拒因计数不在指纹内，因为它必须变动）。单个 4096 B 的超大分片在分配前即被拒
（`rejected_bytes() == 4096`）。

## 7. 组合门面（`src/firewall.rs`）

`ReplicationFirewall` 把预算、限速、放大三层串起来，一个连接一次 `open`：

```text
open            → AssemblyLedger.register + RateLimiter.register + AmplificationGuard::new
begin_tick(t)   → limiter.begin_tick(t) + 每个 guard.begin_tick(t)（非递增一律拒绝）
note_request    → guard.note_request(class, bytes) → 额度
admit_plan      → guard.check（只读）→ limiter.admit → guard.admit（提交）
```

顺序是刻意的：**先做非消耗的可行性检查，再做会记账的提交**。于是「被限速丢弃」不会消耗
放大额度（丢帧不该让攻击者将来更容易申请到额度），而「放大被拒」也不会占掉带宽配额。
`admit_frame` 命中限速时返回 `FirewallVerdict::Drop { scope, field }` 并置
`requires_resync()`；放大被拒返回 `Err(FirewallError::Amplification(_))`。

实测（budget `new(2,4,2048,8192)`、rate `(8192,16,8)/(16384,32,16)`）：

| 场景 | 实测 |
| --- | --- |
| 100 B resync → 申请 3200 B | `Admit`，`peak_ratio_basis_points() == 320_000` |
| 同上再申请 1 B | `Refused { Resync, attempted: 1, allowed: 0, Credit }` |
| 3 帧 100 B 的 AoiFullSnapshot | `Drop { Connection, Frames }`，且 `requires_resync()` |
| 申请 8193 B（burst 8192） | `Refused { Burst, allowed: 8192 }` |
| 第 3 个连接的 `open` | `Rejected { Connections, 2, 3 }`，ledger/limiter/guard 均无残留 |
| 两遍确定性（4 tick × 2 连接） | `admitted_frames() == 16`、`amplification_refusals() == 16`、`dropped() == 0`，两遍逐位相同 |

`FirewallStats` 的拒因分类：`dropped_by(scope, field)`（`scope ∈ {Connection, Global}`、
`field ∈ {Bytes, Frames, Chunks}`）与 `amplification_refusals()` / `resync_required()`。

## 8. 可观测计数总表

| 模块 | 计数 | 用途 |
| --- | --- | --- |
| `ReplayStats` | `accepted` / `rejected_too_old` / `rejected_too_new` / `rejected_replay` / `rejected_cache_full` / `pruned_nonces` | 判断是时钟漂移（too_new）、抓包重放（replay）还是配置错误（too_old） |
| `AmplificationStats` | `requests` / `request_bytes` / `responses` / `response_bytes` / `rejected_credit` / `rejected_burst` / `rejected_tick_ceiling` / `rejected_by_class[3]` / `peak_ratio_basis_points` | 实测倍率与瓶颈在哪一层 |
| `RateLimitStats` | `admitted_*` / `dropped_connection[3]` / `dropped_global[3]` | 区分「恶意流自己撞墙」与「全局拥堵」 |
| `AdmissionStats` | `opened` / `closed` / `reserved_chunks` / `released_chunks` / `reserved_bytes` / `peak_connection_bytes` / `peak_global_bytes` / `rejected[4]` / `rejected_chunks` / `rejected_bytes` | 哪一级预算先撞墙 |
| `FirewallStats` | `admitted_frames` / `admitted_bytes` / `dropped` / `dropped_by_scope[2][3]` / `amplification_refusals` / `resync_required` | 端到端诊断 |

## 9. 测试与证据

| 命令 | 结果 |
| --- | --- |
| `cargo test -p prism_world_network --offline --lib` | **164 passed; 0 failed**（基线 109，+55） |
| `cargo test -p prism_world_network --offline --features crypto --lib` | **185 passed; 0 failed**（基线 119，+66） |
| `cargo fmt -p prism_world_network -- --check` | 通过 |
| `cargo clippy -p prism_world_network --offline --all-targets[ --features crypto]` | 新文件 0 告警；`server_mesh.rs` 既有 10 条、`crypto_transport.rs` 既有 1 条（`new` 参数过多）非本轮引入 |

新增测试分布（`--list` 实测）：`amplification_tests` 12、`rate_limit_tests` 12、
`admission_tests` 10、`firewall_tests` 11、`wire_boundary_tests` 10、
`handshake_replay_tests` 10（crypto 门后）。

## 10. 未覆盖边界（明确不声称的能力）

- 不实现密钥协商之上的身份认证/证书；本 crate 只有 PSK + HMAC。
- 不做真实 socket 层的 SYN/反射放大防护（如 ICMP/UDP 源地址伪造），只约束**应用层**的
  响应/请求字节比。
- 不处理「合法客户端自己狂发请求」的滥用判定（没有信誉系统/黑名单），限速只保证
  其他流不被饿死。
- nonce 缓存容量上界 8192：若一个窗口内合法握手超过该数，会返回
  `ReplayCacheFull`（fail-closed，不是放行）。要放宽需调大常量或换分层时间轮。
- 时钟漂移用的是 tick，宿主必须自己保证 epoch 单调；本 crate 不校验墙钟。

## 11. 决策记录

| 决策点 | 选择 | 理由 |
| --- | --- | --- |
| 放大超限 | **整体拒绝**（`Refused`），不截断 | body 是整体校验的，截断后是语法非法消息，还得重切；拒绝是干净错误，且能靠后续 tick 重新挣额度 |
| 限速超限 | **丢弃**（`OVER_LIMIT_ACTION = Drop`），不排队 | 复制是状态式每 tick 重算，排队帧排出时已过期；排队会把字节上限变成无界内存。丢弃后 `mark_unknown()` → 受放大预算约束的 resync 恢复 |
| 公平性 | **静态均分** `global/n` | 无时钟、无历史，天然确定性；实测单流打满 20 tick，另一流 20/20 全部推进 |
| 握手新鲜度 | 显式 epoch + 闭区间窗口（±300） | 不用系统时间；乱序/漂移 ±300 内不误拒，超出即拒绝 |
| hello 版本 | 硬切 v2，v1 一律拒 | v1 无 epoch，无法判新鲜度；兼容 v1 等于绕过重放窗口 |
| 未分类流量 | 不给任何类别的 credit | 否则一条 resync 请求会顺带给 snapshot 记额度（初版缺陷，见 3.1） |
