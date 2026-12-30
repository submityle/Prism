# 会话端到端复制：宿主驱动、确定性损伤链路、重连与四项预算

本文件记录 `pkg/prism_world_network/src/session_driver.rs` 与
`pkg/prism_world_network/src/transport_sim.rs` 的结构、语义、收敛界与可执行证据。
实现只依赖 `alloc`，不引入新 crate，不修改既有线上格式，也不改 `Cargo.toml`
（证据全部以 `#[path = "../text/unit/…"]` 方式挂在既有 lib target 上）。

## 1. 目标

既有组件各自成立但从未串起来：`aoi.rs` 会裁剪、`bandwidth.rs` 会按字节预算选择、
`scene_tree_delta.rs` / `residency_delta.rs` 会编码分片和装配，但没有任何代码把
「权威状态变更 → AOI 过滤 → 带宽选择 → 编码分片 → 传输 → 解码装配 → apply」
跑通，也没有任何代码在丢包、乱序、重复、延迟下验证过它。本次补齐的正是这一层，
以及它需要的重连与预算护栏。

## 2. 驱动结构

```
SessionDriver
├── authority_scene : SceneTreeState         权威场景树状态
├── authority_residency : ResidencyState     权威驻留状态
├── subjects : Vec<AoiSubject>               AOI 判定用的主体表
├── hub : AoiReplicationHub                  每条连接一个 ConnectionReplication
├── client : ClientReplica                   接收端：两个装配器 + 两个状态机
├── data : PacketSimulator                   受损链路（delta 分片）
└── control : PacketSimulator                可靠有序链路（retraction 批量）
```

`SessionDriver::tick()` 的单帧顺序是确定的：

1. 推进世界 tick，取本端 `ClientReplica::take_resync_request()`；
2. 比较副本版本与 `ConnectionReplication::scene()/residency()` 的版本，落后则累计
   `stall`，达到 `STALL_TICKS`（2）即强制重同步；
3. 在 `ConnectionReplication` 的**克隆**上调用 `plan(...)`；
4. 若返回 `AoiTick::ResyncRequired`，改为调用 `resync(...)`（base=0 全量快照）；
5. 检查「在飞分片 + 本帧分片数 ≤ max_in_flight_chunks」；
6. 通过后才把克隆整体写回 hub（`*hub.connection_mut(id) = candidate`）；
7. 先发 retraction 批量（控制链路），再发每帧分片（数据链路）；
8. 把两条链路上本次到期的包交给 `ClientReplica::receive`；
9. 返回 `TickReport`，其中 `converged()` 直接做
   `client.scene == connection.scene && client.residency == connection.residency`
   的**结构相等比较**。

第 3、6 步是「失败即无副作用」的关键：`plan()` 的所有校验都在函数末尾才提交基线，
外部又在克隆上调用，因此任何被拒的 tick 既不推进 `published`，也不推进 `planned`，
更不会改动基线。

### 2.1 为什么是两条链路

retraction 没有自己的载荷，它只是「请忘掉这个主体」。如果它和 delta 一样会被丢，
客户端就会留下幽灵主体，导致同主体再次进入视野时编码成重复 add 而失败。因此驱动
把下行拆成两路：

| 链路 | 载荷 | 语义 |
| --- | --- | --- |
| data | `PWT1` / `PWR1` 分片（tag 1 / 2） | 受丢包、重复、乱序、延迟影响 |
| control | retraction 批量（tag 3） | 无损、有序 |

这样做不会打乱版本序：retraction 从不推进任何 generation（`retract_scene` /
`retract_residency` 保持 `state.version()` 不变），所以「先忘后收 delta」与
「先收 delta 后忘」落在同一个状态上。

### 2.2 客户端不做局部修补

`ClientReplica` 只通过 `SceneTreeState::apply` / `ResidencyState::apply` 前进。
base 不等于当前 generation 的 delta 会被状态机的 `gate` 判为
`ResyncRequired`，副本置 `needs_resync`，下一帧驱动据此强制全量快照。因此不存在
「跳过一代后在旧状态上硬打补丁」的路径。

## 3. 确定性损伤模拟器

`transport_sim.rs` 的随机数是 split-mix 混合器（`0x9E3779B97F4A7C15` 等常量），
不依赖 `std`、不依赖时间、不依赖哈希种子。

每个被提交的包**恰好抽取 4 个随机量**，顺序固定：

1. `loss_roll`（0..10000）→ 小于丢包率则丢弃；
2. `duplicate_roll` → 小于重复率则多排一份副本（落在下一 tick）；
3. `reorder_roll` → 小于乱序率且 `max_extra_delay_ticks > 0` 则加 `max(extra,1)`；
4. `extra_roll = next_below(max_extra_delay_ticks)`。

因为抽签次数与被抽中的分支无关，随机流不会因为某次丢包而错位，所以
「同种子 ⇒ 同注入序列」是结构性的，不依赖运气。`decisions()` 每提交一个包追加
一个字节（`0` 已排程 / `1` 已丢弃），这就是链路的回放签名。

`ImpairmentProfile::HOSTILE = new(2_000, 1_000, 3_000, 0, 2)`：20% 丢包、10% 重复、
30% 乱序（最多 +2 tick）、基延迟 0。`ImpairmentProfile::LOSSLESS = new(0,0,0,0,0)`。

`deliver(tick)` 用 `BTreeMap::split_off(&(tick + 1))` 取走所有到期副本，因此乱序由
「把副本放进更晚的 tick 桶」自然实现，不存在提前投递。

## 4. 收敛界与实测

### 4.1 界

一次修复需要「每流一片都活着」。单次重同步尝试失败概率至多
`1 - 0.8 × 0.8 = 0.36`。停顿检测每次最多消耗 `STALL_TICKS = 2` 帧，所以 `k` 次尝试
落在 `3k` 帧内、失败概率至多 `0.36^k`；`k = 40`（120 帧）时已低于 `1e-17`。
这就是「有限帧内收敛」的界。

### 4.2 实测（固定种子 `0x0BADC0DE12345678`）

20 帧持续变更 + 之后静默：

| 指标 | 实测 |
| --- | --- |
| 数据分片提交 | 36 |
| 丢包 | 7（19.4%） |
| 重复 | 2 |
| 乱序延迟 | 8 |
| 实际投递副本 | 31 |
| 重同步次数 | 10 |
| 收敛帧 | 第 25 帧（最后一次变更后第 5 帧） |

无损链路上 10 帧/连接数时，客户端状态在第 1 帧拿到 base=0 快照，之后每帧一次增量，
逐帧即收敛，0 丢包、0 重同步（除首帧）。

## 5. 重连语义

`disconnect` 会移除 hub 上的连接、`discard()` 掉两条链路的在飞副本、并让副本
`resume()`（丢弃半成品装配、置 `needs_resync`），但**保留副本已经持有的状态**。
`reconnect` 重新注册一条 `known = false` 的连接。

于是重连后的第一帧必然是 `AoiTick::ResyncRequired` → `resync(...)` → base=0 全量
快照，副本 `apply` 全量后直接跳到当前帧的 generation。断言检查三件事：

1. 重连前副本状态在快照落地前保持不变；
2. 每次 transition 都满足 `target > base`，且 `next.base == previous.target` 或
   `next.base == 0`（全量快照显式重开链），因此**没有版本空洞**；
3. 最后一条 transition 的 `target` 等于副本当前版本，且副本与基线逐字段相等。

`published` 语义保持不变：只有真正发了帧才推进，因此「重连期间中间版本没被发布」
不会在客户端侧形成假空洞——客户端根本不认为那些代存在，它只会要求全量。

## 6. 四项 fail-closed 预算

| 维度 | 字段 | 拒绝点 |
| --- | --- | --- |
| `connections` | `ReplicationBudget::max_connections` | `hub.register`，且只对新 id 生效 |
| `tick_bytes` | `ReplicationBudget::max_tick_bytes` | `plan` 的单条 op 成本检查 / 编码后总字节检查 |
| `in_flight_chunks` | `DriverBudget::max_in_flight_chunks` | 提交基线**之前**，`in_flight + frames` 超限即拒 |
| `pending_chunks` | `DriverBudget::max_pending_chunks` | `assembler.push` **之前**，`received + 1` 超限即拒 |

四者都返回 `DriverError::Budget { kind, limit, requested }`，且都在产生任何副作用
之前拒绝：被拒的 tick 不推进 `published` / `planned`，被拒的分片不进入状态机。
`plan` / `resync` 的 `ReplicationError::BudgetExceeded` 也经 `classify` 归一到同一
`DriverError::Budget` 形状，所以调用方只面对一套预算错误。

## 7. 可执行证据

`pkg/prism_world_network/text/unit/transport_sim_tests.rs`（10 个用例）：
同种子逐字节一致、不同种子注入不同且确实丢包、无损链路零丢弃、HOSTILE 三种损伤
都触发、*幸存* 包恰好投递一次原副本、基延迟不提前投递、乱序不早于计划 tick、
`discard` 清空在飞、超范围概率被拒、RNG 可复现且有界。

`pkg/prism_world_network/text/unit/session_driver_tests.rs`（13 个用例）：

| 用例 | 断言 |
| --- | --- |
| `lossless_link_replicates_every_field_after_ten_ticks` | 10 帧后逐字段等于权威；每帧已收敛；除首帧外无 base=0 |
| `first_tick_is_a_full_snapshot` | 首帧 `TickOutcome::Resynced`、`base=0`、`target=published` |
| `hostile_link_converges_within_a_bounded_number_of_ticks` | 第 25 帧收敛，损伤计数逐项钉住，重同步 10 次 |
| `reconnect_resumes_from_a_full_snapshot_without_a_version_hole` | 重连首帧全量、版本链无空洞、重连后逐字段正确 |
| `connection_budget_minus_one_is_rejected` | `connections=2` 时第三个被拒，连接与 `published` 不变 |
| `tick_byte_budget_below_one_op_is_rejected` | 字节预算降到 `MIN_TICK_BYTES` 时被拒，基线/副本不变 |
| `in_flight_budget_minus_one_is_rejected` | 需要 2 片、上限 1 时被拒，`published` 与副本不变 |
| `pending_budget_minus_one_is_rejected` | 上限 0 时首片即被拒，副本与待装配数不变 |
| `half_a_message_is_never_applied` | 只收到前 n-1 片时 `ChunkOutcome::Pending` 且状态**逐字段未变** |
| `a_duplicated_chunk_is_absorbed` | 同字节重复片判 `Duplicate`，不推进状态 |
| `same_seed_replays_the_session_byte_for_byte` | 两遍 transcript、计数器、副本状态全等 |
| `different_seeds_inject_different_sequences` | 两遍 transcript 与计数器不同，且两边都真丢包 |
| `a_quiet_tick_sends_nothing` | 无变更帧 `Idle`、0 片 0 字节、仍收敛 |

「逐字段等于权威」的判定方式：把权威状态在**副本自己的 generation** 上重建
（`aligned_scene` / `aligned_residency`）再整体比较。之所以要重定版本，是因为
generation 是「产生它的那一帧」，某条流若无变更其基线就不会推进，副本在该流上合法地
停在上一次变更的帧号；内容仍然必须逐树、逐实例、逐组件、逐绑定、逐 sector 相等。
另外单独断言副本版本 == `connection` 基线版本，覆盖 `published` 语义。

## 8. 决策点

1. **收到半片不 apply 只能靠分片**。规划器自身每流每帧最多出一片（chunk 容量取
   `max_tick_bytes`），所以「半片」在正常路径不可达。证据因此直接用
   `SceneTreeDelta::encode_frames(&protocol, small)` 造多片消息，再喂给驱动的真实
   接收路径，而不是伪造一个内部状态。
2. **在飞预算只算数据帧**，不算控制帧。否则「2 片、上限 1」这类拒绝会被控制链路
   的 retraction 批量干扰，语义不清。
3. **停顿检测比 `published`，不比 `planned`**。`published` 是「真的发了帧」的标志；
   虽然它只增不减，但用它判定落后会在一条流合法无变更时误判，故改用两条流各自的
   基线状态版本。
4. **重连不重置副本状态**，只丢半成品装配。这样「保留旧状态 + 全量覆盖」本身就是
   一条可断言的路径；若重连时清零，全量快照就退化成「首次同步」，测不到恢复语义。
5. **控制链路用不同的 RNG 种子**（`seed ^ 0xA5A5…`），避免两条链路共享随机流而
   在统计上互相耦合。

## 9. 未覆盖边界

- 上行链路（客户端 → 服务端）仍是 `session.rs` 的既有可靠通道，本次没有为它加损伤
  模拟。
- 多连接并发只在 `connections` 预算用例里出现（一个副本 + 一个占位观察者），没有做
  多副本的交叉损伤压力测试。
- `server_mesh.rs` 的既有 10 条 clippy 告警未处理（按要求不动该文件）。
