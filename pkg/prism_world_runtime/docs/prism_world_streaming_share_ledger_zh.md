# World 流送 IO 的份额分账（lane 字节预算 + 预取独立池）

日期：2026-12-30。状态：**SHIPPED**（`StreamingShareLedger`、`StreamingShareBudget`、fail-closed 拒绝、随读归还、预取独立池、`cancel_prefetch`、快照与计数）。

本条补上 `prism_world_io_preemption_zh.md` 留下的缺口：抢占层只回答「谁先跑」，不回答「一个 lane 能占多少字节」。没有字节账本时，单个 lane 的突发可以把 backend 准入容量与热点缓冲吃满，而预取读又在同一容量里排队，等于让猜测挤掉需求。分账层把「每 lane 的保留份额」「跨 lane 的有界借用」「预取的独立池」变成可断言的账目，并把「超预算」变成显式拒绝而不是静默排队。

## 接线

`prism_world_runtime::streaming_io_adapter::StreamingCellIoAdapter` 上的两个构造器，均为 opt-in：

```rust
StreamingCellIoAdapter::new(io, table)                       // 不接线：行为与本条之前逐字节一致
    .with_share_budget(StreamingShareBudget::DEFAULT)        // 4 MiB / 2 MiB / 1 MiB + 512 KiB 预取池
    .with_share_ledger(StreamingShareLedger::with_budget(..)) // 或直接接管账本
```

- 不接线（`share == None`）时 `submit` 不预留、`refund` 为 no-op，既有的 `submitted == completed + cancelled + failed + pending` 不变量与全部既有测试不受影响。
- 预取读由请求自己的 `prefetch` 标志决定计到哪个池，与 `lane` 独立；世界侧驱动（`prism_world::streaming_tick`）在 `prefetch_request` 里固定带 `StreamingLane::Speculative`，所以「预取」与「投机 lane」在常规路径上一致。
- 只读观测：`share_ledger()` / `share_snapshot()` / `stats()`；`begin_tick(tick)` 只重置 per-tick 计数；`prefetch_tokens()` 返回在飞预取令牌（升序）。

## 规则与公式

四条保留份额：`reserved = [critical_bytes, near_bytes, speculative_bytes]`，外加独立的 `prefetch_bytes`。账本对每个 lane 记三笔：`own[i]`（自己花掉的）、`borrowed[i]`（从更低 lane 借来的）、`lent[i]`（借给更高 lane 的）。

```text
own_free(i)        = reserved[i] - own[i] - lent[i]
available(lane_i)  = Σ_{j >= i} own_free(j)          // 自己的剩余 + 所有严格更低 lane 的剩余
prefetch_available = prefetch_bytes - prefetch_charged
granted - released = Σ charged + prefetch_charged    // is_balanced()
```

- **先自己、后借、只向更低 lane 借**：`Critical` 先吃自己的 `own_free(0)`，不足再按 `Near → Speculative` 就近逐级借；`Near` 只能借 `Speculative`；`Speculative` 谁都不借。于是「投机读吃掉 Critical 保留份额」在结构上不可能发生，不需要任何运行时检查。
- **借出要记账**：被打借的 donor 记 `lent[donor] += take`，借钱方记 `borrowed[i] += take`。少了 `lent` 一侧，两条 lane 就会花掉同一个剩余字节。
- **fail-closed**：请求字节大于 `available` 时整笔拒绝，账本零改动（拒绝分支在任何计数之前返回），`rejected += 1`（预取则 `prefetch_rejected += 1`），并返回 `StreamingCellIoAdapterError::ShareExceeded { lane, prefetch, requested, available }`。不做「部分满足」——部分满足会让一次读的成功与否依赖它前面那笔读的大小。
- **精确回退**：`StreamingShareGrant` 记录 `bytes` 与拆解 `own` / `from_near` / `from_speculative`，`release(grant)` 逐字段退回原来的池，因此退款与借入顺序无关，也不会把借来的字节退给借钱方自己的份额。
- **预取独立池**：预取不借任何 lane，任何 lane 也借不到预取池。这是「需求突发不会被已排满的预取队列挡住」的**结构性**保证（与 `prism_world` 侧的让位是两道互补的闸：那边让出 backend 槽位，这边不让预取占需求字节）。

## 退款路径

一笔预留必须恰好退一次。三个入口都走同一个 `refund(Option<StreamingShareGrant>)`：

1. `absorb(terminal)`：完成 / 失败 / 取消三种终态消费掉 `PendingRead` 时退款（成功发布的字节另由 `payload` 持有，见下）。
2. `cancel(token)`（trait）→ 固有 `cancel_token(token)`：从 `tokens` 取出 `PendingRead` 后立即退款，再走 backend 取消。
3. `retire(token)`：`poll` 遇到 backend 级 `Poll::Ready(Err)` 需要丢弃令牌映射时退款；取消成功而 terminal 迟到的情况计入 `orphans` 并同样退款。

不变量由 `StreamingShareSnapshot::is_balanced()` 钉住：`granted - released == Σ charged + prefetch_charged`。违反只可能是「退两次」或「一次没退」，两条确定性测试与 `retiring_a_read_refunds_its_share` 各自覆盖一条路径。

## 预取与容量

- `submit` 的顺序是「解析请求 → lane/优先级映射 → **预留** → pump → 提交 backend」。预留放在 backend 之前，所以超预算的读不占 backend 准入容量；`TokenExhausted` 与 `io.submit` 失败两条早退路径都显式退款，不会漏账。
- `cancel_prefetch(limit)`：按令牌升序（最老优先）取消最多 `limit` 笔在飞预取，每笔同时计入 `prefetch_cancelled` 与 `prefetch_preempted`；用于在需求突发时腾出 backend 容量。取消后调 `pump()`，避免已入队的取消终态占着准入名额。
- `prefetch_tokens()` 供上层决定取消哪些（世界侧驱动已有自己的 `(distance, sector)` 让位顺序，这里只提供机制）。

## 诊断

`StreamingShareSnapshot`（`tick` / `budget` / `reserved` / `charged` / `borrowed` / `lent` / `available` / `tick_granted` / `prefetch_reserved` / `prefetch_charged` / `tick_prefetch_granted` / `granted` / `released` / `rejected` / `prefetch_rejected`）与 `StreamingCellIoStats` 的六个新计数：`prefetch_submitted` / `prefetch_completed` / `prefetch_cancelled` / `prefetch_preempted` / `share_rejected`，以及 `StreamingShareLedger::available(lane)` / `prefetch_available()` 的即时查询。`tick_granted`/`tick_prefetch_granted` 是 per-tick 计量（`begin_tick` 归零），累计量在 `granted`/`released`。

## 端到端实测

四条行为测试 + 一条确定性测试（`text/unit/streaming_io_adapter.rs`）：

| 用例 | 预算 | 断言要点 |
|---|---|---|
| `a_critical_read_borrows_the_unused_lower_lane_shares` | 2 / 2 / 4 + 8 | 第一笔 2 字节 `Critical` 全额自付（`own = 2`）；第二笔 4 字节拆成 `from_near = 2`、`from_speculative = 2`；`charged = [6,0,0]`、`borrowed = [4,0,0]`、`lent = [0,2,2]`；此时三 lane 的 `available` 都是 2（未被借走的 2 字节对所有 lane 可达）；退两笔后 `available = [8,6,4]`、`released = 6`。 |
| `a_speculative_read_cannot_take_the_critical_reserve` | 16 / 0 / 0 + 0 | `Speculative` 读被 `ShareExceeded` 拒绝（`requested = 16`、`available = 0`），`share_rejected = 1`，backend 零请求、零令牌，账本只有 `rejected` 变化；随后同一 sector 的 `Critical` 读仍可提交。 |
| `a_prefetch_read_is_billed_to_the_separate_pool` | 16 / 0 / 0 + 8 | 预取读记 `prefetch_charged = 8` 而 `charged = [0,0,0]`；第二笔预取被拒（`prefetch_rejected = 1`、`rejected = 0`），`Critical` 的 `available` 仍是 16。 |
| `retiring_a_read_refunds_its_share` | 8 / 8 / 8 + 8 | 需求读完成后 `charged = [0,0,0]`、`released = 8`、`retained = 1`（发布出去的字节不再计入在飞份额）；预取经 `cancel_prefetch(1)` 取消后 `prefetch_charged = 0`、`released = 16`、`granted == released`、`is_balanced()`。 |
| `cancelling_a_prefetch_read_frees_backend_capacity` | 64 × 4 | 两笔在飞预取时 `cancel_prefetch(1)` 只取消最老的一笔（`in_flight` 2 → 1、`cancel_calls = 1`），释放的槽位**同一 tick** 被一笔 `Critical` 需求占用（`in_flight` 回到 2），`prefetch_preempted = 1`、`share_rejected = 0`。 |
| `share_accounting_is_deterministic_across_runs` | 8 / 4 / 4 + 8 | 同一脚本连跑两遍，两个 `StreamingShareSnapshot` 与整个 `StreamingCellIoStats` 逐字段相同；单次 trace 内 `granted = 24`（8 自付 + 8 借入 + 8 预取）、`rejected = 1`、`charged = [16,0,0]`、`borrowed = [8,0,0]`、`lent = [0,4,4]`、`tick_granted = [16,0,0]`、`is_balanced()`。 |

## 多维质量评估（§12）

| 维度 | 现状 | 依据与说明 |
|---|---|---|
| 性能 | 满足 | 预留 `O(3)`（三个 lane 的减法与求和）、退款 `O(1)`，每请求多 5 个 `u64`（grant）；无堆分配、无锁、无 `HashMap`，均在 `submit` 的一条直线路径上。 |
| 效果 | 满足 | lane 保留份额、跨 lane 借用、fail-closed、预取隔离、精确退款五个性质各有测试见证；`is_balanced()` 是可断言的入库不变量。 |
| 易用性 | 满足 | opt-in：不接 `with_share_budget` 完全兼容旧行为；`StreamingShareBudget::DEFAULT` 可直接用；拒绝是显式 `ShareExceeded` 而不是 `None`。 |
| 易维护性 | 满足 | 单一 `StreamingShareLedger` 类型不侵入 backend；`forbid(unsafe_code)`、零 `unwrap`/`panic`；规则写在类型文档的 `# Rules` 段。 |
| 易拓展性 | 部分 | lane 固定 3 个（`[u64; 3]`、`StreamingLane::index`），加 lane 需同步改数组长度与借用循环；预算按字节而非按请求数，做「按请求数配额」需另加一层。 |
| 易迭代性 | 满足 | 无破坏性变更：新增类型 + 两个 opt-in 构造器 + `StreamingCellIoStats` 的新字段（外部若穷尽式构造该结构体会编译失败，仓内两处字面量已同步）。 |
| 健壮性 | 满足 | 全 `Result` 路径；拒绝时账本零改动（先算后写）；退款幂等性由「每笔预留只存在于一个 `PendingRead`/grant 里」保证；backend 错误 latch 与退款互不干扰。 |
| 安全 | 不适用 | 不涉 `unsafe`、不加依赖、不触文件系统；字节数全用 `saturating_*`/`u64`，无溢出路径。 |

### 取舍

- 偏向「结构上不可侵占」而非「运行时检查」：让 `Speculative` 谁都不借、预取不借任何人，就把两条最危险的侵占路径变成类型与公式层面的不可能，代价是 `Near`/`Speculative` 在 `Critical` 空闲时也拿不到对方份额（`available` 已按「严格更低 lane」限定了可见范围）。
- 偏向 fail-closed 而非部分满足：因为一次读要么整读要么不读，部分满足会让「是否成功」依赖前序读的大小，调度界就没法写。
- 偏向字节而非请求数：`CellReadRequest` 已有 `requested_len()`，按字节不需要额外元数据；代价是同样字节下大请求比小请求更难被拒（但这正是热点缓冲的语义）。
- 偏向「预取独立池 + 世界侧让位」两道闸：只在世界侧让位，预取仍可能先把需求字节占满；只在这里隔离，backend 槽位仍可能被在飞预取占住。两处都要有。

### `PLANNED`

1. **按请求数配额**：当前只按字节；若需「每 lane 最多 N 个在飞请求」，应在 `StreamingShareLedger` 旁加一个计数账本（同样 fail-closed），不改本层公式。
2. **份额自适应**：`StreamingShareBudget` 目前由调用方静态给出；按历史命中/拒绝率调整需要先有真实负载数据（`--offline` 下无磁盘与资产包尾延迟）。
3. **拒绝的可观测出口**：`ShareExceeded` 目前经 driver 记为 deferral 字符串，与 `PLANNED` 里的结构化错误通道是同一件事（`prism_world` 侧把 `StreamingCellIo::Error` 换成枚举后一并解决）。

## 复现与回归（2026-12-30 实测）

```text
CARGO_TARGET_DIR=/private/tmp/prism-t-qos CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 \
  CARGO_BUILD_JOBS=2 cargo test -p prism_world_runtime --offline                                  # 205 passed
CARGO_TARGET_DIR=... cargo test -p prism_world_runtime --features streaming_tick --offline          # 225 passed
CARGO_TARGET_DIR=... cargo test -p prism_world_runtime --features streaming_tick,tasks --offline    # 245 passed
cargo fmt -p prism_world -p prism_world_runtime -- --check                                         # 干净
cargo clippy -p prism_world_runtime --features streaming_tick --all-targets --no-deps --offline -- \
  -D warnings -A clippy::too_many_arguments -A clippy::unusual_byte_groupings                      # exit 0
```

`-D warnings` 在本条新增/改动文件（`src/streaming_io_adapter.rs`、`text/unit/streaming_io_adapter.rs`、`src/lib.rs` 的导出行）上零告警；仓库既有两条与本条无关（`src/lib.rs` 的 `submit_stream_request` 8 参数、`src/decoded_scene_host_tests.rs` 的十六进制分组），故复现命令带两个 `-A`。

## 帧工作量预算的协作边界（v0.1.0 增量 2）

`prism_world::streaming_tick` 新增了**帧工作量预算**（`StreamingFrameBudget` / `StreamingFrameSnapshot`，
设计见 `pkg/prism_world/docs/streaming_tick_design_zh.md` §12）。它与本模块的分账是两套独立拒绝源，
接触面只有一个方法：`StreamingCellIo::classify_submit_error`。

- adapter 把 `StreamingCellIoAdapterError::ShareExceeded { .. }` 归类为 `StreamingIoDenial::LaneShare`，
  其余一律 `Other`。驱动据此把分账拒绝记入 `StreamingTickStats::lane_share_denied` 与
  `StreamingSectorDeferral.cause == LaneShare`，**不**计入任何 `frame.deferred_*`。
- 提交失败（含分账拒绝）一律退款：被拒的读不占帧预算，`frame.used_of(Io)` 只等于本帧真正到达
  provider 的读数量；反之帧预算推迟的读根本没进 adapter，因此不会增加 `share.rejected`。
- 两侧各自的恒等式互不影响：分账侧 `granted - released == Σ charged + prefetch_charged`，
  驱动侧 `submitted == completed + cancelled + failed + pending`；帧预算推迟的工作仍在
  `demands`/`prefetch` 队列里，既不是分账泄漏，也不是 adapter 的 `pending`/`retained`。
- 语义差异（如实暴露，不做归一）：分账拒绝是「本帧无字节额度」，帧预算推迟是「本帧无 work 单位」；
  前者不抬 `budget_pressure()`，后者在对应维度上直接给 100。

### 共存实测（`pkg/prism_world_runtime/text/unit/streaming_io_adapter.rs` 增量 2 项）

`share_denials_and_frame_budget_deferrals_stay_independent`（5 个 sector，三相）：

1. 分账四路额度全 0、帧 io 上限 1：连续 2 帧共 **10** 次 `LaneShare` 拒绝，`used_of(Io) == 0`
   （每次拒绝都退款），`frame.deferred_demand_reads == 0`，`share.rejected == lane_share_denied`；
2. 分账恢复 `StreamingShareBudget::DEFAULT`、帧 io 上限收到 1：每帧最多 1 个读、其余 4 条记为
   `FrameBudget(Io)` 推迟，`budget_pressure() == 100`，`share.rejected` 停在 10 不再增长；
3. 两者全部放开：5 个 sector 全部提交，`retained == 0`、`buffered == 0`、`pending == 0`。

`a_frame_budget_deferral_is_not_a_share_leak_once_the_lane_recovers`：分账饿死 2 帧（6 次拒绝、
`used_of(Io) == 0`、零帧推迟）后只 `set_budget(DEFAULT)`，不再额外驱动：队列在 8 帧内把 3 个 sector
全部提交，`share.rejected` 恒为 6，全程 `share.is_balanced()`。

两项测试共同证明：帧预算推迟的工作没有被分账当成泄漏，分账拒绝也没有被帧预算记成自己的推迟。
