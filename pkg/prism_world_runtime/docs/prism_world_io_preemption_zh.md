# World 流送 IO 抢占与跨队列无饥饿

日期：2026-12-30。状态：**SHIPPED**（`PreemptiveCellIo` 分级抢占、chunk 边界让步、预留式无饥饿与重构回归）；**PLANNED**（局部区间续读、真实磁盘/资产包尾延迟基准、GPU 直传链路）。

本条补上 `docs/prism_world_shared_priority_zh.md`「单个 poll 不会被抢占，持续高优工作仍可能饿死低优或普通工作」与 M3 条目「共享动态优先级已接入但不提供抢占或跨队列无饥饿保证」的缺口。既有机制一条未改：共享 `Arc<prism_tasks::PriorityCell>` 仍是唯一实时优先级状态，静态 `u32` 流送分数与 `PriorityCellIo` 契约原样保留。

## 接线

`PreemptiveCellIo<I: CellIo>` 是包在任意既有 backend 外的准入层，不替换 `ScheduledCellIo` / `IoSchedulerAdapter` / `RoutedCellIo`：

```text
PreemptiveCellIo<ScheduledCellIo<PathCellProvider>>        // 静态分数 lane
PreemptiveCellIo::with_shared_priority(ScheduledCellIo<..>) // 同时保留 Arc<PriorityCell>
```

- `new(io, PreemptLimits)`：`PreemptLimits::new(capacity, window)`，`capacity` 是未消费请求上限（与 backend 自己的准入预算一致），`window` 是并发运行 leg 上限。`window < capacity` 时抢占才有等待者。
- `with_policy(PreemptPolicy)`：`LaneThresholds`（静态分数 → lane，默认 `32` / `64`，与 `DemandSource.priority + (load_radius - distance)` 的实际量级对齐；`static_scores_ignored()` 供只用实时 lane 的调用方）、`aging_quantum`（默认 8）、`max_credits`（默认 2，夹在 1..=3）。
- `with_shared_priority(io, limits)`（feature `tasks`）：同时实现 `PriorityCellIo`，`submit_with_priority` 保留原 `Arc` 并在每次准入/重启时采样；未用该构造器时共享提交返回 `SubmitError::Provider`，不静默降级为静态优先级。
- 只读观测：`limits/policy/stats/decisions/len/is_empty/waiting_len/waiting_per_lane/base_lane_of/effective_lane_of/retains_priority/into_inner`。`PreemptStats` 记录 `admissions/reservations/preemptions/restarts/rejected_legs/unattributed_terminals`。

## 排序与 lane 推导

三个 lane：`Critical(0) < Urgent(1) < Normal(2)`，索引越大越不紧急。有效 lane 的推导只有三步，且都基于既有两个优先级轴：

1. 静态分数分桶：`LaneThresholds::lane_of(request.priority())`；
2. 与实时 `PriorityCell` 取**更紧急**者（`Priority::Critical|High` → `Critical`，其余 → `Normal`），绝不做数值 max，`u32::MAX` 的预取也压不过被提升的请求；
3. 按 `age_steps + credits` 提升，`age_steps = (decisions - slot.order) / aging_quantum`，饱和于 `Critical`。

准入键是 `(有效 lane, lane 索引, 入队序号, RequestId)` 的稳定全序；同 lane、同分数按入队 FIFO。所有容器为 `BTreeSet<WaitKey>` / `BTreeMap` / `VecDeque`，`WaitKey` 把 `(credits 降序, 静态分数降序, 入队序号升序)` 打进一个 `u64` 前缀并以 `RequestId` 收尾，因此没有任何 HashMap 迭代顺序参与决策。

## 抢占检查点

抢占只发生在一个位置：**provider 的 chunk 边界**。`evaluate_preemption` 判定需要让步时只调用 `I::cancel(leg)`，不会再写任何已启动的 leg 状态；既有 backend（`IoScheduler`）的 `ActiveOperation::poll` 只在两次 chunk 之间观察取消，因此

- 不会在 chunk 中间撕裂读取：被取消的 leg 在下一个边界返回 `Cancelled`，从不返回半个 chunk；
- 中途放弃走的是既有取消路径：`I::cancel` + 既有配额/身份回收，`PreemptiveCellIo` 不新建第二条取消通道，也不触碰 backend 的字节配额账本；
- 取消唤醒停驻的 reader 仍由 backend 负责（本层不注册自己的 waker）。

被抢占请求在同一 `PreemptibleCellIo` 内保留**同一个调用方可见 `RequestId`**：内部 leg id 只存在 `by_leg` 映射里，重启时重新 `submit` 得到新 leg，终态按 leg 反查回原身份。`absorb` 把内部 `Cancelled` 吞掉，调用方看不到抢占；`credits += 1`（上限 `max_credits`）后重新入队。

抢占的取舍是**整请求重读**：`CellReadRequest` 没有区间长度设置器，`ReadSummary` 也不允许外部构造，因此本层无法只续读剩余区间。代价上界为每次抢占浪费 ≤ `io_bytes`，单请求累计 ≤ `max_credits × io_bytes`，见 `PLANNED`。

## 无饥饿机制与可测界

两条机制叠加，缺一不可：

1. **配额预留**：每 `aging_quantum`（默认 8）次准入决策中有一次（`decisions % A == A-1`）忽略优先级键，强制放行**最不紧急非空 lane 的队首**。`PreemptStats::reservations` 只在该队首确实属于更不紧急 lane 时 +1。这是硬保证，与洪流强度无关：洪流再快也只消耗决策计数。
2. **等待提升 + credits**：等得久（`age_steps`）和被抢占过（`credits`）都会提升有效 lane；credits 到达 `max_credits` 后请求与 `Critical` 同紧急，不可能再被"严格更紧急"的到达抢占，所以同一请求不会被同一洪流无限重启。

已实现的界（`PreemptPolicy` 上三个 `const fn`，文档注释与实现同源）：

| 量 | 公式 | 含义 |
|---|---|---|
| `admission_bound(r)` | `A × (r + 1)` | 仅计预留决策，`r` 为同 lane 或更不紧急的排队前驱数 |
| `admission_bound_with_restarts(r)` | `(m + 1) × A × (r + 1)` | 抢占生效时，前驱自身也会被重启，各自最多被准入 `m + 1` 次 |
| `completion_bound(r, chunks)` | `admission_bound_with_restarts(r) + chunks` | 到读完最后一 chunk 的端到端上界 |

实数（`text/unit/io_preempt_starvation.rs`，`A = 8`、`m = 2`，持续每个决策都投递一个 Critical）：

| 场景 | 实测 | 界 |
|---|---:|---:|
| `r = 0`（目标就是 lane 队首） | 6 次准入 | `admission_bound(0) = 8` |
| `r = 3`（三个同 lane 请求在前） | 78 次准入 | `admission_bound_with_restarts(3) = 96` |
| 端到端完成（`r = 0`，`chunks = 2`） | 22 次 poll | `completion_bound(0, 2) = 26` |

界的前提写清楚：每次准入决策都还腾得出一个 window 槽位。槽位耗尽是 capacity 背压（`SubmitError::Backpressure`），不是优先级饥饿；`r` 无界增长的**同 lane** 洪流不在上表覆盖范围（见 `PLANNED`）。跨 lane 洪流不受影响，因为预留只看决策计数。

## 复杂度与每请求状态

- 准入：`O(L + log n)`，`L = 3` 只查三个 lane 的队首，`n` 为排队数（`BTreeSet` 插入/删除）。**不扫描等待集合**。
- 抢占目标：`O(window)`，`window` 是策略常量（默认 2），不是排队规模；每个活跃 leg 重算一次有效 lane，这正是 credits/age 能阻止二次抢占的原因。
- 每请求额外状态：`Slot` 固定 16 字节（`leg: u64` + `order: u32` + `lane: u8` + `credits: u8` + `state: u8`，含 1 字节填充），由 `slot_policy_state_is_sixteen_bytes` 断言；其余 `Entry` 本就持有请求与（可选）`Arc`，不复制优先级值。

## 不变量

- **未消费终态仍占 capacity**：`in_flight()` 是 `entries.len()`，取消只把终态推进 `ready`，直到调用方 `poll_completion` 取走才递减；满额提交返回 `Backpressure { capacity }`，绝不静默丢弃。
- **取消唤醒停驻 reader**：委托给 backend 的 `cancel`，本层不改唤醒协议。
- **provider 不能伪造他人取消 ID**：本层独占调用方身份空间，未知 id 的 `cancel` 返回 `false` 且不触碰 backend（`cancelling_an_unknown_identity_is_a_no_op` 断言无 cancel 调用、backend leg id 全部 ≥ 1000）。
- **失败/取消关联不变**：`Failed` 原样透传并保留原身份；取消后迟到的 payload 被改写成 `Cancelled`（`late_payload_after_cancel_is_suppressed`），不提交半个 cell；无法归属的终态计入 `unattributed_terminals` 而不是 panic。
- **确定性**：同输入同顺序产出同准入序列、同计数器、同 trace（`identical_input_repeats_the_same_trace`、`flood_ordering_is_reproducible`）。
- **不吞错**：backend 拒绝启动时请求退回原 lane 并计入 `rejected_legs`，不丢请求（`backend_rejection_keeps_the_request_queued`）。

## 复现入口

```text
CARGO_TARGET_DIR=/private/tmp/prism-t-preempt CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 \
  CARGO_BUILD_JOBS=2 cargo test -p prism_world_runtime --offline
CARGO_TARGET_DIR=... cargo test -p prism_world_runtime --features tasks --offline
CARGO_TARGET_DIR=... cargo test -p prism_world_runtime --features asset_container_mmap --offline
cargo clippy -p prism_world_runtime --all-targets --no-deps -- -D warnings
cargo fmt -p prism_world_runtime -- --check
```

2026-12-30 实测（Apple M2 / macOS，`CARGO_BUILD_JOBS=2`）：默认 lib `205 passed`；`--features tasks` lib `224 passed`；`--features asset_container_mmap` lib `218 passed` + integration `5 passed`；每个组合各重复 3 轮结果一致。`cargo fmt --check` 干净。`clippy -D warnings` 在新改文件上零告警；仓库既有两处告警仍在且与本条无关：`src/decoded_scene_host_tests.rs:15`（`0xD3C0_DED` 十六进制分组）与 `src/lib.rs:1346`（`submit_stream_request` 的 `too_many_arguments (8/7)`），二者在 `git show HEAD:` 中已存在；加 `-A clippy::unusual_byte_groupings -A clippy::too_many_arguments` 后全 crate `all-targets` 零告警通过。

新增测试 20 项：`text/unit/io_preempt.rs` 13 项（含 3 项 `tasks` 门控）+ `text/unit/io_preempt_starvation.rs` 7 项（复用 `MockIo` 的准入/取消统计）。**未新增基准**：本条不声明 wall-clock/尾延迟数字，上表是准入/poll 次数统计，不是 CPU 时间，也不是 GPU 或磁盘吞吐。

## 多维质量评估（§12）

| 维度 | 现状 | 依据与说明 |
|---|---|---|
| 性能 | 部分 | 准入 `O(L + log n)`、抢占目标 `O(window)`、每请求 16 字节，均有测试/实现对照；未做真实磁盘与资产包的 P50/P95/P99，属 `PLANNED`。 |
| 效果 | 满足 | 三级 lane 与既有静态分数/`PriorityCell` 兼容（`lane_thresholds_only_matter_through_the_static_score`）；抢占只在 chunk 边界；20 项新增回归覆盖抢占、credit 上限、迟到 payload、容量、确定性、未知身份取消。 |
| 易用性 | 部分 | 默认 `PreemptPolicy::default()` 可直接用，`with_shared_priority` 一个构造器接入 `tasks`；但调用方须自行选 `capacity/window`，且 `window` 选成 1 会让抢占代价最直观（测试就这么做），文档已写明量纲。 |
| 易维护性 | 满足 | 单文件 `src/io_preempt.rs`，不侵入既有 backend；`no_std + alloc`、`forbid(unsafe_code)`、零 `unwrap/expect/panic`；模块顶注释讲清为什么需要预留而不是只靠 lane。 |
| 易拓展性 | 部分 | lane 数 `LANE_COUNT = 3` 与 `WaitKey` 的位宽打包写在常量里，加 lane 需同步改位宽；`PreemptPolicy` 已把量子/credit 参数化，作为扩展点的容量有限。 |
| 易迭代性 | 满足 | 无破坏性变更：新类型、新 feature 门控（`tasks`）路径，既有 `CellIo`/`PriorityCellIo`/`ScheduledCellIo` 语义与签名不变；设计文档与 M3 条目各加一段。 |
| 健壮性 | 满足 | 全 `Result`/`Option` 路径；未知终态与未知身份都计数而非 panic；`dying` 守卫保证同一时刻只有一个 leg 在等取消，避免重复计数；确定性由两条测试钉住。 |
| 安全 | 不适用 | 不涉 `unsafe`、不加依赖、不触文件系统；身份空间由本层独占，未知 id 取消为 no-op。 |

### 取舍

- 偏向「可验证的界」而非「最小重读」：因为 `CellReadRequest` 无区间续读、`ReadSummary` 不可构造，放弃局部续读，换取抢占语义简单且不伪造 summary；代价是每次抢占重读整请求，上界 `max_credits × io_bytes`。
- 偏向「预留硬保证」而非「纯 aging」：实测 aging 单独无法救回低静态分数目标（同 lane 提升到 `Critical` 后仍输给更高静态分数），所以预留才是界的来源，aging 只负责缩短平均等待。
- 偏向「整请求身份不变」而非「新 id 重发」：调用方无需重新登记，取消/失败关联与容量账本都不需要改；代价是内部多一层 `by_leg` 映射。

### `PLANNED`

1. 局部区间续读：需要 `CellReadRequest` 暴露区间长度与可组合的 `ReadSummary`（跨 crate 改动），完成后可把抢占代价从整请求降到剩余区间。
2. 同 lane 无界洪流的有限界：当前界以 `r`（前驱数）为参数；若同 lane 到达率无界，`r` 无界增长时没有有限界，只能靠 aging 保证「会动」。方案是给同 lane 也加 deficit 轮转，需先在真实负载上确认真实排队深度。
3. 真实尾延迟基准：`--offline` 下无磁盘/资产包负载，本条只有准入次数统计；真实冷盘与资产包场景的 P50/P95/P99 属后续独立验收。
4. GPU 直传链路：与本条正交，仍按 M3 原条目验收。

## streaming tick 适配层（`StreamingCellIo` ↔ `CellIo`）

`prism_world::streaming_tick` 的 IO 抽象是它自定的最小 `StreamingCellIo`，与本 crate 的 `CellIo`
（`CellReadRequest` / `RequestId` / `IoCompletion` / `Context` 驱动）不同。v0.1 时该 trait 只有
`submit(SectorId)` / `poll(u64)` / `cancel(u64)` 三方法，本层只能整 cell 读、只能交出后端已有缓冲的 `Vec`、
无法逐 tick 透传 lane；**v0.2 起这三处缺口在 `prism_world` 的接口层被补齐**（引擎未发布，允许破坏性变更），
本层同步接上：`src/streaming_io_adapter.rs`，feature `streaming_tick = ["std", "prism_world/scene_host"]`
（`scene_host` 是 `StreamingCellIo` 本身的门控），**不新增外部依赖**；`prism_asset`/`prism_ecs`/`prism_scene`
只进 `[dev-dependencies]`，供端到端 fixture 使用，因此默认 `no_std + alloc` 构建与 205/224/218+5 三个基线不变。

### 公开 API

| 项 | 作用 |
|---|---|
| `StreamingCellIoAdapter<I: CellIo, S: CellRequestSource = CellRequestTable>` | 把任意 `CellIo`（含 `PreemptiveCellIo<I>`）暴露成 `StreamingCellIo`，新增 `with_range_policy` / `with_priority_map` / `with_priority_cell`（`tasks`） |
| `CellRequestSource` / `CellRequestTable` / `MissingCellRequest` | sector → `CellReadRequest` 的注册表；新增可选方法 `request_for_range(sector, ByteRange)`，默认实现 = 收窄 `request_for` 的 `with_byte_len` |
| `RangePolicy::{Strict, WholeCellFallback}` | 后端不支持区间时的两种**显式**策略：`Strict`（默认）把区间原样下发，完成后校验长度，不符即 `BackendIgnoredRange`；`WholeCellFallback` 明确回退整 cell 并记 `range_fallbacks` |
| `StreamingPriorityMap` | 把「lane + tick 分数」映射成后端静态优先级：`score_for(lane, score) = base(lane) + min(score, span-1)`，默认 `Critical=64 / Near=32 / Speculative=0 / span=32` |
| `AssetContainerStreamingIo<S: CellRequestSource = CellRequestTable>` | `feature = asset_container`：直接用 `AssetContainerCellProvider::open_cell` 取 `CellPayload`，可把 `Mapped` 窗口以 `Cow::Borrowed` 交给 tick 驱动（mmap 零拷贝） |
| `StreamingCellIoStats` | 单调计数 + 三个 gauge，泄漏判据 `submitted == retired()`，`is_balanced()` 再要求 `pending == 0 && buffered == 0 && retained == 0`；新增 `range_reads` / `range_fallbacks` / `payloads_released` / `retained` |
| `StreamingCellIoAdapterError<E, S>` | 原有 `Request` / `SectorMismatch` / `Submit` / `Backend` / `TokenExhausted` / `UnknownToken` / `UnexpectedCancellation`，新增 `RangeOutOfBounds{sector,offset,len,io_bytes}` / `BackendIgnoredRange{token,expected,actual}` / `HandleExhausted` / `UnknownHandle` |
| `MAX_TERMINALS_PER_POLL = 64` | 单次 `pump` 吸收终态的上限，`with_max_terminals_per_poll` 可调 |
| `backend()/backend_mut()/source()/into_backend()/stats()/pending_tokens()/buffered_tokens()/retained_handles()/drain_terminals()/sector_of(u64)` | 诊断与收尾；`AssetContainerStreamingIo` 另有 `retained_payload(handle) -> Option<&CellPayload>` |

### 借用字节：句柄 + 访问器（与 `prism_world` 同一条决策）

`StreamingCellPayload<'a>` 的字节是 `Cow<'a, [u8]>`，而 `poll(&mut self)` 不能返回借用值（载荷一旦被驱动保留，
对 provider 的可变借用就不释放）。因此本层把「完成」与「字节」拆开，与 `prism_world` 的接口一一对应：

- `poll(token)` 只返回 `StreamingCellCompletion { sector, handle }`（`Copy`）；
- `payload(handle) -> Result<StreamingCellPayload<'_>, E>` 借用一次，`Cow::Borrowed` 直接指向后端缓冲
  （`CellIo` 路径指向 `IoCompletion::Completed{bytes}` 移交进来的 `Vec`；`AssetContainerStreamingIo` 路径指向
  `CellPayload::Mapped` 的 mmap 窗口）；
- `release(handle)` 删槽并计数，之后再用该句柄取字节返回 `UnknownHandle`。

所有权设计（为何否决「返回借用值」「输出参数」「`Arc` 视图」三种方案）写在
`pkg/prism_world/docs/streaming_tick_design_zh.md` §2.1，本层不自立一套。

### 区间读

1. `StreamingCellRequest.range: Option<ByteRange>` → 适配器先校验
   `len == 0 || offset + len > manifest.io_bytes` → `RangeOutOfBounds`（**提交前**拒绝，后端零调用）。
2. `RangePolicy::Strict`（默认）：`source.request_for_range(sector, range)` 生成带 `with_byte_len` 的
   `CellReadRequest`，`CellReadRequest::io_request()` 把它翻成 `ReadRequest::new(offset, requested_len)`；
   完成后校验 `bytes.len() == expected_len`，不符 → `BackendIgnoredRange{expected, actual}`（**不存字节**、
   `failed += 1`）——这就是「后端忽略区间必须显式报错」的落地。
3. `RangePolicy::WholeCellFallback`：明确整 cell 读，`range_reads` 与 `range_fallbacks` 同时 +1，
   即「明确回退并记账」，不存在静默忽略。`AssetContainerStreamingIo` 默认走这条，因为
   `AssetContainerCellProvider::open_cell` 只接受 `offset == 0` 且长度等于 `io_bytes` 的请求
   （`validate_request` 的 `InvalidByteOffset` / `LengthOverflow`），它没有子区间能力。

`CellReadRequest` 因此新增（本 crate，非破坏性新增）：私有字段 `byte_len: Option<u64>`、`with_byte_len(len)`、
`byte_len()`、`requested_len()`（`byte_len.unwrap_or(manifest.io_bytes)`）、`byte_range()`、
`with_priority(priority)`；`io_request()` 改为 `ReadRequest::new(self.byte_offset, self.requested_len())`。
既有 `with_byte_offset` / `with_expected_checksum` 语义不变。

### lane / 优先级逐 tick 透传

驱动每 tick 用 `StreamingDemandRules` 重新派生 lane 与分数，随当次 `submit` 下发；适配器把它映射到
`PreemptiveCellIo` 的优先级轴（即 `CellReadRequest.priority`，`io_preempt.rs` 用
`policy.lane_thresholds.lane_of(request.priority())` 决定 `IoLane`、并作为桶序键）。

**为什么需要 `StreamingPriorityMap` 而不是直接透传分数**：`priority_score = rank * (deadline + 1) + min(age, deadline)`
最大只有 `3 * 5 + 4 = 19`，而 `LaneThresholds::default() = new(32, 64)`，直接把 19 透传会把三档 lane **全部压成
`Normal`**（比改造前更差）。默认映射 `Critical=64 / Near=32 / Speculative=0 / span=32` 让默认阈值恰好还原三档，
lane 内仍按 age 排序（`base + min(score, 31)` 单调于分数，且不越过上一档 base）。lane 与后端 lane 的对应：

| tick lane | `score_for` 区间 | 默认 `IoLane` |
|---|---|---|
| `Critical` | 64..=95 | `Critical` |
| `Near` | 32..=63 | `Urgent` |
| `Speculative` | 0..=31 | `Normal` |

`feature = tasks` 时另有共享通道：`with_priority_cell(Arc<PriorityCell>)` 会把映射后的分数再
`boost_to(Priority)`（`Critical ≥ 64`、`32..=63` → `High`、`16..=31` → `Normal`、`1..=15` → `Low`、否则
`Background`）。`PriorityCell` 单调只升，所以它是**附加**通道（让已经在飞的请求被看见），精度仍由静态分数负责。

### 令牌映射与取消/泄漏防护

- 令牌是自有的单调 `u64`（`next_token: Option<u64>`，内部只与 `RequestId::new(NonZeroU64)` 互转），**永不复用**；耗尽返回 `TokenExhausted` 而不是回绕。句柄同理（`next_handle` 从 1 起，`checked_add` 溢出返回 `HandleExhausted`）。
- 双向表：`tokens: BTreeMap<u64, PendingRead{request, sector, expected_len}>` 与 `requests: BTreeMap<u64 /* RequestId */, u64 /* token */>`，终态归因 `O(log n)`；`sector_of` 可反查，`pending_tokens`/`buffered_tokens` 供测试断言。
- 字节槽位单独一张表 `payloads: BTreeMap<StreamingCellHandle, StoredPayload{sector, bytes}>`，`retained_handles()` 暴露键集合。
- `cancel` 的顺序是「先删两张表 → 再 `io.cancel(id)` → 再 `pump`」：后端已把 `IoCompletion::Cancelled` 排在队列里时，映射已经不在，适配器把它计进 `orphan_terminals`（不是静默丢弃，也不是误记到别的 token）。若该令牌已完成但驱动尚未取字节，`cancel` 会**同时删掉对应 `payloads` 项**，否则那次取消就泄漏一个槽位。
- 进度只发生在 `submit`/`poll`/`cancel` 内的 `pump()`，不建线程、不自唤醒、不 sleep：同一 tick 序列两次运行逐字段相同。

### 错误对齐（不吞错）

`CellIo::Error` 没有 `Debug` 约束，而 `StreamingCellIo::Error: Debug`，所以 `impl StreamingCellIo` 带
`where I::Error: core::fmt::Debug`，由实现处补上约束而不是放宽语义。错误路径全部可观测：
`Failed{error}` → `Backend(error)`；后端级 `Poll::Ready(Err(e))` 被 **latch** 到 `backend_error`
（`backend_errors` 计数），下一次 live `poll` 返回 `Backend(e)`，driver 按退避重试该 sector；
非本适配器发起的 `Cancelled` 终态 → `UnexpectedCancellation{token}`；
完成事件自称的 sector 与登记不符 → `SectorMismatch`；未知令牌/句柄 → `UnknownToken` / `UnknownHandle`。
`poll` 绝不把错误折成 `None`。

### 端到端测试与实测

`text/unit/streaming_io_adapter.rs` 16 项（14 常开 + 1 `tasks` + 1 `asset_container_mmap`）。原有 11 项的断言
全部保留（只是 `submit` 换成带 `StreamingCellRequest` 的形式、零拷贝断言改为 `adapter.payload(handle).as_ptr()`），
新增 5 项：

- `a_ranged_read_reaches_the_backend_and_reads_only_the_interval`：`ByteRange::new(8, Some(8))` →
  断言后端收到 `byte_range() == 8..16`、`requested_len() == 8`，**后端计数 `bytes_read() == 8`**（只读所需字节），
  `payload.len() == 8`、`range_reads == 1`、`range_fallbacks == 0`、`release` 后 `is_balanced()`。
- `a_backend_that_ignores_the_interval_is_reported`：后端按整 cell（24 字节）交回 4 字节区间 →
  `Err(BackendIgnoredRange{expected: 4, actual: 24})`、`failed == 1`、`retained == 0`（宽出来的载荷没被存下）、`is_balanced()`。
- `a_range_outside_the_cell_is_rejected_before_submission`：`ByteRange::new(20, Some(8))` 对 24 字节 cell →
  `RangeOutOfBounds{sector, offset: 20, len: 8, io_bytes: 24}`，后端 `started_requests()` 为空、`submitted == 0`、`range_reads == 0`。
- `a_tick_lane_becomes_the_backend_priority`：`Near` + 分数 5 → `priority() == 37`（= 32 + 5）；
  三档在 `LaneThresholds::default()` 下分别落 `Critical`/`Urgent`/`Normal`；同时断言裸分数 19 会落 `Normal`，作为映射必要性的证据。
- `a_mapped_cell_payload_is_borrowed_from_the_mapping`（`asset_container_mmap`）：真实 v2 容器文件 + mmap
  → 断言 `retained.is_mapped()`、`payload.as_bytes()` 与「header ++ body」逐字节相等、`payload.len() == io_bytes`，
  且两个不同 cell 的 `as_ptr() - range.start` **相等且 `% 4096 == 0`**。

**零拷贝证据（mmap 借用）**：两个 sector 的载荷分别来自同一容器文件的两个 raw entry，`is_mapped() == true`，
两者 `as_ptr() - range.start` 得到**同一个页对齐基址**（`% 4096 == 0`）。也就是说两块字节相差的距离正好等于
它们在容器里的窗口距离 —— 只有「都指向同一块页对齐映射」才可能成立；若是复制出来的两份 `Vec`，两个
`as_ptr() - range.start` 会是无关联的堆地址。`stats` 侧同时满足 `submitted == 2`、`delivered == 2`、
`payloads_released == 2`、`is_balanced()`。

> 边界：`MmapRangeSource::mapped_bytes()` 是 `prism_asset_container` 的 `pub(crate)`（`src/range_source.rs:494`），
> 且该 crate 与 `asset_container_provider.rs` 都不在写集内，所以无法直接断言「`as_ptr()` 落在
> `mapped_bytes()` 区间内」。上面这条是**几何等价证明**，不是含入断言；在 `prism_asset_container` 补一行
> `pub fn mapped_bytes()` 即可把证据升级为区间包含（属后续一行改动，不改语义）。

端到端场景不变：8 个 cell，`PreemptiveCellIo<MockCellIo>`（`PreemptLimits::new(16, 2)`，window 2 < 需求集），
`StreamingTickBudget::new(8, 4, 4)`，`StreamingDemandRules::new(1, 4)`，每条 leg 需 8 次 poll（`CHUNKS = 8`），
共 60 tick。2026-12-30 实测（Apple M2 / macOS，`CARGO_BUILD_JOBS=2`，目标目录 `/private/tmp/prism-t-cow`）：

- 抢占真的发生：`PreemptStats { admissions: 120, reservations: 8, preemptions: 37, restarts: 37, rejected_legs: 0 }`；断言 `preemptions > 0 && restarts > 0`。
- 完成顺序受 lane 影响但结果集确定：存在「晚提交的 cell 早完成」的反转，8 个 sector 全部提交过至少一次。
- 无饥饿实测界：最不紧急 sector 首次提交 tick 5，之后 20/33/45/57，最坏间隔 **15 tick**；同参数下
  `completion_bound(queued_ahead = 7, chunks = 8) = 200` tick，断言 `15 ≤ 200`。
- 令牌与句柄无泄漏：`submitted == completed + cancelled + failed`、`pending == 0`、`buffered == 0`、`retained == 0`、
  `is_balanced()`、后端 `in_flight() == 0`。
- 确定性：同一场景跑两次，`Vec<StreamingTickStats>`（60 个 tick）、`StreamingCellIoStats`、`PreemptStats`、
  后端 `started_tags`、最低优先级完成 tick 表全部逐字段相等。

### 复现与回归（2026-12-30 实测）

```text
CARGO_TARGET_DIR=/private/tmp/prism-t-cow CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 \
  CARGO_BUILD_JOBS=2 cargo test -p prism_world_runtime --offline                                   # 205 passed
CARGO_TARGET_DIR=... cargo test -p prism_world_runtime --features tasks --offline                   # 224 passed
CARGO_TARGET_DIR=... cargo test -p prism_world_runtime --features asset_container_mmap --offline    # 218 lib + 5 integration
CARGO_TARGET_DIR=... cargo test -p prism_world_runtime --features streaming_tick --offline          # 219 passed
CARGO_TARGET_DIR=... cargo test -p prism_world_runtime --features streaming_tick,tasks --offline    # 239 passed
CARGO_TARGET_DIR=... cargo test -p prism_world_runtime --features streaming_tick,asset_container_mmap --offline # 233 lib + 5
cargo fmt -p prism_world -p prism_world_runtime -- --check                                          # 干净
cargo clippy -p prism_world_runtime --features streaming_tick --all-targets --no-deps --offline -- -D warnings
```

`clippy -D warnings` 在本条新增/改动文件（`src/streaming_io_adapter.rs`、`text/unit/streaming_io_adapter.rs`、
`src/lib.rs` 的导出行）上零告警；仓库既有两条仍在且与本条无关：`src/lib.rs:1402`（`submit_stream_request` 的
`too_many_arguments (8/7)`，`git show HEAD:` 已存在，当前行号是本条新增行导致的位移）与
`src/decoded_scene_host_tests.rs:15`（`0xD3C0_DED` 十六进制分组）。因此严格 `-D warnings` 的 all-targets 命令会因
这两条**既有**错误退出非零，需加 `-A clippy::too_many_arguments -A clippy::unusual_byte_groupings` 才返回 0；本层不动它们。

### `PLANNED`（剩余两项，均不阻塞本层）

1. **无背压/结构化错误通道**：`submit` 的 `Err` 被 driver 以 `Debug` 字符串记入 deferral，适配层无法区分
   `SubmitError::Backpressure` 与 `RequestIdExhausted`，driver 只能统一退避；也没有「稍后再试」的显式信号。
   需要 `prism_world` 侧把 `StreamingCellIo::Error` 换成结构化枚举。
2. **`None` 语义不足**：`poll -> Option<...>` 无法区分「后端暂无进展」与「该令牌不存在」，本层用 `UnknownToken`
   错误表达后者，但同一 tick 内每令牌只 poll 一次的限制仍在 `prism_world` 侧。

已补齐（v0.2）：区间读（`ByteRange` + `RangePolicy`）、borrowed payload（`Cow` + 句柄 + `payload()`/`release()`）、
lane/优先级逐 tick 透传（`StreamingCellRequest.lane/priority_score` + `StreamingPriorityMap` + `tasks` 的
`PriorityCell` boost）。
