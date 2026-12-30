# prism_world 确定性世界流式 tick 驱动设计

- 版本：v0.3（v0.1 补齐借用载荷/区间读/逐 tick lane 优先级；v0.2 补预取分账与帧工作量预算；v0.3 把 HLOD 层级选择接进同一 tick，见 §13）
- 适用引擎：Prism（脱离 Bevy 后的独立引擎，`edition 2024`，`no_std + alloc`，纯 CPU、无 GPU、无 runtime 依赖）
- 状态：**SHIPPED**（实现 + 专项测试 + 既有回归通过；`--test streaming_tick` 现 37 项、合计 110 passed；
  §7 是 v0.1 切片的历史记录，当前数字见 §13.8）。
  `prism_world_runtime` 侧的 `StreamingCellIoAdapter` / `AssetContainerStreamingIo` 适配**已落地**（见 §8.1）。
- 关联：`pkg/prism_world/docs/scene_unified_reload_transaction_zh.md`、`docs/prism_world_system_implementation_zh.md` M1–M3
- 回链模块：`pkg/prism_world/src/streaming_tick.rs`、`pkg/prism_world/src/hlod_tick.rs`、
  `pkg/prism_world/text/unit/streaming_tick.rs`

## 1. 缺口与目标

有两个缺口，且它们互相牵制：

1. **依赖方向**。`prism_world_runtime` 依赖 `prism_world`，所以 `prism_world` 不能反向引用 runtime 的
   `CellIo` / `PreemptiveCellIo` 作为 IO 抽象，否则成环。因此本驱动在 `prism_world` 内**自定义**一个最小
   trait：`StreamingCellIo`（提交一个 sector 读请求 / 轮询已完成结果 / 取消），只表达「一个 sector 一次读取」
   这一件事，不携带 runtime 的任何类型。runtime 侧的 `PreemptiveCellIo` 以后以*适配器*形式实现该 trait，
   方向仍是 runtime → world，不成环。
2. **只有事务、没有 tick 循环**。`reload_cells_and_trees_atomic` 只回答「一次提交如何原子完成」，不回答
   「需求如何派生优先级」「IO 如何受预算准入」「完成如何回填」「超预算如何不丢需求」「高压下如何不饿死」。
   这些问题是策略，散落在调用方就会各自发明一套，且不可测。

本设计把这套循环固定成**五阶段 tick**，并把「提交」整体委托给既有统一事务：驱动自己不发布任何
scene 状态，只决定**这一 tick 提交哪些 sector**。

目标（全部可测、全部在本切片内）：

- 每 tick 五阶段顺序固定且可断言（`StreamingTickPhase::ORDER`）；
- 任一阶段失败都不产生半提交，被推迟的 sector 与失败原因进入统计，下 tick 可重试；
- 每 tick 有 IO 提交上限与 cell 提交上限，超预算不丢需求，且**任何 sector 不会无限期饿死**（有界证明 + 测试）；
- 同一输入两次运行 tick 序列产出逐字段相同的结果（含顺序、日志与载荷指纹）；
- 每 tick 返回可观测统计（各阶段计数、排队长度、被推迟 sector、失败原因、载荷字节与校验和）。

## 2. 公开 API

| 项 | 语义 |
|---|---|
| `StreamingCellIo` | 驱动唯一依赖的 IO 抽象，五方法：`submit(&mut self, StreamingCellRequest) -> Result<u64, Self::Error>`（返回请求令牌）、`poll(&mut self, token) -> Option<Result<StreamingCellCompletion, Self::Error>>`（`None` = 未就绪）、`payload(&self, handle) -> Result<StreamingCellPayload<'_>, Self::Error>`（借用字节）、`release(&mut self, handle) -> bool`、`cancel(&mut self, token) -> bool` |
| `StreamingCellPayload<'a> { sector, bytes: Cow<'a, [u8]> }` | 一次读取的**字节视图**：`Borrowed` 时直接指向 provider 的 mmap/缓冲，`Owned` 时接管后端移交的 `Vec`；自带 sector 身份，用于识别错配 |
| `StreamingCellCompletion { sector, handle }` | 一次读取的**完成事件**（`Copy` + 整数句柄），与字节解耦：完成时后端仍持有字节，句柄只是借条 |
| `StreamingCellHandle` | provider 侧字节槽位的不透明句柄（`u64`），`release` 前有效；跨 tick 保存不会与 `&mut self` 冲突 |
| `StreamingCellRequest { sector, range, lane, priority_score }` | 一次提交的全部输入：sector + 可选区间 + **本 tick** 的 lane 与分数（逐 tick 重新派生，不是提交时快照） |
| `ByteRange { offset, len: Option<u64> }` | 区间读描述：`len = None` 表示「到 cell 末尾」，`ByteRange::whole()` 表示整 cell；越界由 provider 拒绝 |
| `StreamingLane` | 三档 lane：`Critical`（距离 0）/ `Near`（≤ `near_radius`）/ `Speculative`（其余），`rank()` = 3/2/1 |
| `StreamingDemandRules` | `near_radius` + `starvation_deadline`（`DEFAULT` = 1 / 4）；`lane_for(distance)`、`priority_score(lane, age)` |
| `ObserverPose` | 观察者所在 sector，需求距离由 `SectorId::distance`（Chebyshev）算出 |
| `StreamingTickBudget` | `max_io_submissions` / `max_cell_commits` / `max_tree_commits`（`DEFAULT` = 8 / 4 / 4） |
| `StreamingTickConfig` | 观察者 + 规则 + 预算三件套，`set_observer` 可在 tick 间移动观察者 |
| `StreamingSectorState` | `Pending`（待提交 IO）/ `InFlight`（已提交，等完成）/ `Ready`（已完成，等提交） |
| `StreamingSectorDemand` | 单个 sector 的需求快照：lane、distance、age、score、是否晋升、状态、失败次数 |
| `StreamingSectorDeferral` | 一次推迟：sector、阶段、原因字符串、可重试的 tick 序号 |
| `StreamingTickPhase` + `ORDER` | 五阶段枚举与规范顺序数组，`stats.phases` 直接来自 `ORDER` |
| `StreamingTickStats` | 每 tick 统计：tick 序号、阶段、需求数、lane 计数、三队列长度、`submitted`/`completed`/`committed`/`evicted` 顺序、`committed_trees`、deferrals、`payload_bytes`、`payload_checksum`、`commit_attempted`、`persistence_snapshot` |
| `StreamingTickReport<C, H>` | `stats` + `committed: Option<SceneReloadOutcome>` + `commit_error` + `physics_error` |
| `StreamingTickFailure<C, H>` | `phase` + `report: Box<StreamingTickReport<C, H>>`（box 是为了让热路径 `Result` 的 `Err` 臂保持小） |
| `StreamingPhysicsHook` / `NoopPhysicsHook` | 阶段 ⑤ 的本地插槽（**不引 physics crate**）：`after_commit(&World, tick, &[SectorId], &[SceneTreeKey]) -> Result<(), Self::Error>` |
| `StreamingTickDriver::tick` | 唯一 tick 入口，签名见下 |

```rust
impl<'world, 'state, P, I, T> StreamingTickDriver<'world, 'state, P, I, T>
where
    P: SceneEcsProvider,
    P::Error: core::fmt::Debug,
    I: StreamingCellIo,
    T: NestedSceneProvider,
{
    pub fn tick<H>(
        &mut self,
        demanded: &[SectorId],
        candidates: &[SceneTreeKey],
        limits: NestedSpawnLimits,
        hook: &mut H,
    ) -> StreamingTickResult<P::Error, H::Error>
    where
        H: StreamingPhysicsHook;
}
```

驱动同时持有 `SceneEcsHost`、`&mut SceneTreeLedger`、可选 `&AppendOnlyLog`、树 provider 与 IO provider，
这样 host 不可能在驱动背后改 scene 真值，阶段 ④ 的原子性不会被绕过。构造与访问：`new(host, ledger, trees, io, config)`、
`with_log(Option<&AppendOnlyLog>)`，以及 `host()`/`ledger()`/`trees()`/`io()`/`config()`/`set_config`/`set_observer`/
`tick_index`/`demand_count`/`demands()`。

### 2.1 拥有权与生命周期：为什么 `poll` 只交句柄

这是本次接口演进的核心决策，也是唯一能把「借用字节」与 `&mut self` 同时留在类型系统里的做法。

**问题**。若沿用 v0.1 的 `poll(&mut self) -> Option<Result<StreamingCellPayload<'_>, E>>`，
返回值的生命周期来自 `&mut self`：只要驱动还想保留这份载荷（推迟重试、下一 tick 提交都要保留），
那个 `&mut self` 借用就一直活着，于是**无法再调用 `submit`/`poll`/`cancel`**。
而驱动把 `io` 与载荷放在同一个结构里，保留载荷 = 保留对 `io` 的可变借用 —— 直接自相矛盾。
这正是「返回借用值的 `&mut self` 方法」的经典死结，`no_std` + `#![forbid(unsafe_code)]` 下更不能用自引用结构绕过。

**候选与取舍**：

| 方案 | 结论 | 理由 |
|---|---|---|
| ① `poll` 返回借用载荷 | 否决 | 载荷被保留则 `&mut self` 借用不释放，后续任何调用都编译不过（见上） |
| ② `poll` 接受输出参数（`&mut Vec<u8>`） | 否决 | 必须把字节拷进驱动缓冲区，正好毁掉零拷贝与 mmap 借用这两个目标 |
| ③ 返回 `Arc` 视图 | 否决 | 每 tick 热路径加一层堆间接与原子计数，且仍无法表达「借用 mmap」而无拷贝或 `unsafe` 自引用 |
| ④ **完成事件 + 句柄 + 借用访问器**（采纳） | 采纳 | `poll` 只交出 `Copy` 的 `{ sector, handle }`；字节通过 `payload(&self, handle)` 按需借用；`release(&mut self, handle)` 交还槽位 |

采纳方案的关键点：

- **借用被限制在一次测量内**。`fn payload(&self, handle) -> Result<StreamingCellPayload<'_>, E>` 的
  `'_` 只与这一次 `&self` 绑定；驱动在 ④ 的测量循环里取长度与指纹，循环结束即释放借用，
  从不把借用与 provider 一起存进结构体。因此不需要 `unsafe`、不需要自引用、`forbid(unsafe_code)` 依旧成立。
- **句柄是纯整数**，可跨 tick 保存（推迟重试要保留、驱逐要 release），与 `&mut self` 无生命周期关系。
- **不变量**：句柄从 `poll` 返回起有效，直到 `release` 或 `cancel`；对未知/已释放句柄取载荷必须返回 `Err`，
  不允许静默给空切片。`release` 返回 `false` 表示句柄已不归该 provider 所有。
- **身份校验有两处**：`StreamingCellCompletion.sector`（完成事件自称的 sector，错配在这里发现并 `release` 后推迟）
  与 `StreamingCellPayload.sector`（字节来自哪个 sector，提交前再校验一次）。
- `Cow<'a, [u8]>` 让同一 trait 同时服务两类后端：能借的（mmap / 常驻缓冲）给 `Borrowed`，
  只能移交所有权的（`Vec` 出队）给 `Owned`；驱动侧统一按 `payload.bytes.as_ref()` 计数与折叠指纹。

### 2.2 区间读与逐 tick 优先级

- **区间读**：`StreamingCellRequest.range: Option<ByteRange>` 由驱动从 `set_read_range(sector, range)` 读取
  （`clear_read_range` 撤销，`read_range` 查询；`ByteRange::whole()` 等价于撤销并直接删除表项，
  因此「整 cell」不产生额外分配与分支）。这是 **sector 粒度** 的读窗口，而不是每次 submit 的临时参数：
  抢占重启时「只补缺失区间」是对同一 sector 的持续策略，放在驱动级才有意义。
  语义：`offset` 相对 cell 流起点；`len = None` 表示读到末尾；`len = Some(0)` 与越界区间是非法的，
  provider 必须显式报错而不是静默整 cell（runtime 侧见 `prism_world_io_preemption_zh.md`）。
- **逐 tick 优先级**：`lane` 与 `priority_score` 每 tick 在 ① 阶段由 `StreamingDemandRules` 重新派生，
  然后**随每 tick 的 `submit` 一起下发**。因此「lane 提升」不需要（也不能）在提交后修改：
  本次提交带的就是本次 tick 的结论；未提交的 sector 下一 tick 自然带上新结论。

## 3. 五阶段固定顺序

`tick` 内部严格按 `StreamingTickPhase::ORDER` 顺序推进，`stats.phases` 就是该数组的副本，测试直接断言
`stats.phases == StreamingTickPhase::ORDER` 以及各阶段计数出现的先后。

### ① Demand——需求派生

先去重 `demanded`（`BTreeSet`），再对**已存在**的每个条目 `age_ticks += 1`、重算 `promoted = age >= starvation_deadline`；
不在本 tick 需求集里的条目被**驱逐**：取消其 in-flight 令牌（若存在）、移出队列、记入 `stats.evicted`。
然后对每个需求 sector 计算 `distance = observer.distance(sector)`、`lane = rules.lane_for(distance)`、
`score = rules.priority_score(lane, age)`：新条目 age = 0，lane/score 当场派生。

lane 规则（可测、写死）：距离 0 → `Critical`；`0 < distance <= near_radius` → `Near`；其余 `Speculative`。
score 规则：`rank * (deadline + 1) + min(age, deadline)`。`span = deadline + 1` 保证「更紧急 lane 的*最老*年轻需求」
仍排在「更宽松 lane 的*最新*年轻需求」之前——即 lane 优先在年轻档内成立，老化只在 lane 内部重排；
跨 lane 的插队由 ② 的**晋升类**单独负责，不混进 score。这样 score 可读、可断言，且不会出现
「老化把 Speculative 顶到 Critical 之上」的隐式行为。

### ② IO admission——IO 准入

取所有 `state == Pending` 且 `retry_at <= tick` 的 sector，按调度键升序排序，取前
`max_io_submissions` 个，逐个 `io.submit(request)`，其中 `request` 由 `cell_request(sector)` 组装：
本 tick 的 `lane`/`priority_score`（取自 `DemandEntry`）+ `read_ranges[sector]`（若设置了区间）。
成功则记 `token`、状态转 `InFlight`、记入 `stats.submitted`；
失败则 `defer_pending(IoAdmission)`（失败次数 +1，`retry_at = tick + backoff`，状态回 `Pending`），
原因字符串进 `deferrals`。**超预算的 sector 不丢**：它们保持 `Pending`，下一 tick 参与同一排序。

调度键（`DemandEntry::sort_key`）：

```
( promoted ↓, primary ↓, lane.rank() ↓, sector ↑ )
primary = if promoted { age_ticks } else { priority_score }
```

`Reverse` 把升序排序变成「大者优先」，末位的 `SectorId` 让键成为**严格全序**，因此每 tick 被服务的集合
不依赖插入顺序或迭代顺序——这是确定性的根，也是无饥饿证明的根（见 §5）。

### ③ Completion——完成回填

对本 tick 所有 `InFlight` 条目各 poll 一次：

- `None` → 保持 `InFlight`；
- `Ok(completion)` 且 `completion.sector == sector` → 存 `handle`，状态转 `Ready`，记入 `stats.completed`；
- `Ok(completion)` 但 sector 错配 → 先 `io.release(completion.handle)`（不泄漏槽位），再
  `defer_pending(Completion)`（令牌清空）；推迟原因保留 v0.1 文案
  `"payload sector {:?} does not match request {:?}"`；
- `Err(e)` → `defer_pending(Completion)`，原因 `format!("{e:?}")`。

③ 只搬句柄、不搬字节，所以完成回填是 `Copy` 成本，且完成事件不会把 provider 的借用带进驱动的账本。

③ 结束后快照三队列长度（`queued_pending` / `queued_in_flight` / `queued_ready`），因此这三个数字是
「本 tick 结束时」的真实排队量，而不是阶段 ① 之前的残值。

### ④ Commit——统一原子提交

取所有 `Ready` 且 `retry_at <= tick` 的 sector，按同一调度键排序，截到 `max_cell_commits`；
`candidates` 排序后截到 `max_tree_commits`。若两者皆空，则 `commit_attempted = false`，不触碰 scene 真值。
否则调用一次：

```rust
self.host.reload_cells_and_trees_atomic(
    &cells, self.ledger, &trees, &self.trees, limits, self.log,
)
```

**树先 cell 后**的顺序由该事务内部保证（它先 stage 树、再 `StagedTreeBatch::commit`，最后
`publish_staged_cell_batch`），驱动不重复实现、也不改变这个顺序。

字节在**事务之前**测量（`measure_ready_payloads`）：对每个待提交 sector 调
`io.payload(handle)`，累加 `payload.bytes.len()`、以 `fnv1a64` 折叠 `payload.bytes.as_ref()`；
`payload_bytes` / `payload_checksum` 的口径与 v0.1 逐字节等价（同一条 seed 链）。
取不到载荷（无句柄 / `Err` / `payload.sector` 与 Ready sector 不符）时该 sector 改为
`defer_ready(Commit)`（原因 `"ready sector has no payload handle"` / `"payload sector does not match the ready sector"` /
`format!("{error:?}")`），并从本 tick 的提交候选里剔除 —— 不拿空载荷冒充成功。

成功：`committed = Some(outcome)`，逐个把已提交 sector 移出队列，并 `io.release(handle)` 交还槽位
（此时字节已折叠进统计，槽位可以安全复用），`persistence_snapshot` 取自 outcome。
失败：对**每个** `Ready` sector 调 `defer_ready(Commit)`（保持 `Ready`、**保留句柄**、`retry_at` 退避），
`commit_error = Some(e)`，`committed = None`，`commit_attempted = true`。

驱逐路径（① 或 ③ 里删条目）与 `defer_pending` 同样成对处理：先 `take` 出句柄，出了借用作用域再
`io.release(handle)`，因此任何一条失败/驱逐路径都不会留下无人引用的字节槽位
（测试 `a_ready_payload_is_released_when_its_sector_is_evicted` 断言 `retained == 0`）。

### ⑤ Physics——可选物理钩子

仅当提交成功时执行 `hook.after_commit(world, tick, &committed_cells, &committed_trees)`。
钩子看到的是**已提交**的世界；它失败不回滚（见 §4），`physics_error = Some(e)`，`phase = Physics`。
生产侧接物理 crate 的适配器不在本切片（不引 physics crate），测试用 `CountingHook` 桩。

## 4. 失败原子性与重试

| 阶段 | 可能的失败 | 世界侧已发布状态 | 记录与重试 |
|---|---|---|---|
| ① Demand | 无（纯计算，无 IO、无提交） | 不变 | — |
| ② IO admission | `submit` 返回 `Err` | 不变（只动驱动本地账本） | `defer_pending(IoAdmission)`，退避后重试 |
| ③ Completion | `poll` 返回 `Err`；payload sector 错配 | 不变 | `defer_pending(Completion)`，令牌清空，退避后重试 |
| ④ Commit | 统一事务返回 `SceneReloadError::Cell/Tree` | **完全不变**（事务内部已丢弃 cell staging 并保留旧树/旧 cell/旧持久化序号） | 每个 Ready sector `defer_ready(Commit)`，payload 保留，下 tick 重试 |
| ⑤ Physics | 钩子返回 `Err` | **已完全提交**，不回滚 | 记 `physics_error`，`phase = Physics`，报告仍带 `committed` |

三条论证：

1. **①②③ 不可能半提交**：它们只写驱动自己的 `BTreeMap`，`SceneEcsHost` 的借用被驱动独占，
   没有任何路径能在这三阶段发布 cell 或树。
2. **④ 的原子性来自事务本身，而不是驱动的补偿**：`reload_cells_and_trees_atomic` 先校验树、再 stage 树、
   再 stage cell，任一失败时把已 staged 的替换全部 despawn 并返还旧状态；提交点之后不可失败。
   驱动在 ④ 失败时**不做任何手工回滚**（手工回滚正是上一类 bug 的来源），只是让 sector 留在 `Ready`。
3. **⑤ 之后没有「半提交」这个概念**：提交已经完成且一次成型，钩子只是观察者。把钩子失败报成
   `Err(StreamingTickFailure { phase: Physics, report: 含 committed })` 而不是回滚，是因为回滚已提交的
   原子事务会制造比失败本身更大的不一致。

测试用三条独立断言锁住这一点，且都以 `world.entity_count()` 作为「半提交」的强探测器：

- `commit_failure_defers_the_ready_cells_and_retries_next_tick`：provider 的 `stage_cell_reload` 第 1 次失败 →
  断言 cell marker 仍是旧值、`entity_count` 不变、deferral 阶段为 `Commit`；第 2 tick 成功提交；
- `tree_failure_keeps_cells_and_old_trees_intact`：树 replay 失败 → 断言两个 cell 的 marker 仍是旧的、
  `entity_count` 与 tick 前相同、`ledger.root(key)` 仍指向旧树且 `world.contains(old_tree)`；
- `physics_failure_keeps_the_committed_cells`：钩子失败 → 断言新 cell 已生效、`entity_count` 已增长、
  报告 `committed.is_some()` 且 `physics_error.is_some()`。

## 5. 预算与无饥饿

### 5.1 预算

三个上限各自作用在不同阶段，超限一律**留队列**、绝不丢需求：

- `max_io_submissions` 限制 ② 每 tick 的 `submit` 次数；
- `max_cell_commits` 限制 ④ 每 tick 提交的 cell 数；
- `max_tree_commits` 限制 ④ 每 tick 带给事务的候选树数（事务自身的候选集合闭合性不变）。

`max_io_submissions == 0` 或 `max_cell_commits == 0` 是合法的（`eligible` 直接返回空），用于「本 tick 只观察
不推进」；此时需求仍在队列里，不会丢失。失败重试有 `retry_backoff(failures) = clamp(failures, 1, 8)` 的有界退避，
避免一个永久失败的 sector 每 tick 抢占配额；但它仍留在队列里，age 继续增长，所以退避不构成新的饿死源。

### 5.2 无饥饿：两层键 + 晋升

调度键刻意做成**两层**，这就是全部论证：

- **未到 deadline**：lane 压过 age，新工作按紧急度优先服务——这是「按 lane 预留」；
- **到达 deadline**：需求被**晋升**，lane 降为第一顺位 tie break，**age 主导**。晋升类因此退化为
  纯「最老者优先」服务，等价于把 lane 预留按需求逐个展开。

推进性证明（成立条件：provider 最终会完成或失败每个请求，这是 IO provider 的既有契约）：

> 取任一被持续需求的 sector `x`。只要它还在队列里，它的 age 每 tick 严格 +1，所以最多
> `deadline` tick 后它被晋升且**一直保持**晋升。在晋升类里能排在 `x` 之前的，只有比它更老的条目；
> 新出现的需求 age 从 0 开始，不可能更老；而每 tick 都服务队头，队头被服务后即离开队列（age 清零）。
> 于是「比 `x` 老的需求数」是有限且单调不增的，每被服务一个至少减一，且没有任何新需求能插到 `x` 前面。
> 因此 `x` 必定成为队头并在**至多「比它老的需求数」个 tick**内被服务——无论需求集增长多快。

④ 的提交队列用同一个键，所以该论证同时覆盖「发布」而不只是「发起 IO」。
综合的等待界：`deadline + ceil(N / max_io_submissions) + L + 1`（`N` = 持续需求数，`L` = IO 完成所需 tick 数）。

### 5.3 实测

`sustained_pressure_serves_every_sector`：8 个 sector 每 tick 全部重新需求，`max_io_submissions = max_cell_commits = 2`、
`starvation_deadline = 4`、内存 provider 延迟 1 tick。实测「首次提交 tick」= 2, 2, 3, 3, 5, 5, 6, 6，**最坏 6**；
测试断言 `worst <= 12`（即 `deadline + ceil(N / B) + L + 1 = 4 + 4 + 1 + 1 = 10` 再留 2 tick 余量），
并额外断言每个 sector 都被提交过（无遗漏）、`k+1` 次加压后没有 sector 停留在队列里。

## 6. 确定性

- 所有队列是 `BTreeMap` / `BTreeSet` / 排序后的 `Vec`，从未观察到哈希迭代序；
- 每个比较器都以 `SectorId` / `SceneTreeKey` 收尾，是严格全序，因此被服务的集合与顺序与插入顺序无关；
- 无时钟、无随机、无并发、无 `HashMap`、无 `Instant`；
- 载荷内容通过 FNV-1a 折叠进 `payload_checksum`，所以「字节内容」也进入可比对的快照。

`tick_sequence_is_deterministic` 用同一份输入跑两次，一次正序、一次逆序传入 demand 列表，
逐字段比较 6 个 tick 的 `StreamingTickStats`（`PartialEq` 覆盖 `submitted`/`completed`/`committed`/`evicted`
的顺序、`deferrals`、`payload_bytes`、`payload_checksum`、`committed_trees`），断言全等。

## 7. 验证（真实执行）

```
CARGO_TARGET_DIR=/private/tmp/prism-t-cow CARGO_PROFILE_DEV_DEBUG=0 \
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
cargo test -p prism_world --features scene_host --offline
```
- `--lib` 既有回归：**52 passed / 0 failed**；
- `--test scene_transaction`：**10 passed / 0 failed**；
- `--test streaming_tick`：**16 passed / 0 failed**（v0.1 的 13 项 + 本次 3 项，合计 78 passed / 0 failed）。

16 项测试：`tick_runs_the_five_phases_in_order`、`commit_waits_for_the_completion_phase`、
`demand_lanes_and_scores_follow_the_observer`、`io_admission_is_budgeted_and_keeps_a_stable_order`、
`commit_failure_defers_the_ready_cells_and_retries_next_tick`、`tree_failure_keeps_cells_and_old_trees_intact`、
`physics_failure_keeps_the_committed_cells`、`persistence_snapshot_is_committed_with_the_cells`、
`eviction_cancels_the_in_flight_read`、`mismatched_payload_is_deferred_then_retried`、
`submit_and_poll_failures_back_off_and_retry`、`sustained_pressure_serves_every_sector`、
`tick_sequence_is_deterministic`，以及本次新增：
`a_ranged_read_reaches_the_provider_and_reads_only_the_interval`（区间只读 8 字节：
`served_bytes == 8`、`payload_bytes == 8`、`retained() == 0`、`released.len() == 1`；撤销区间后累计 24 字节）、
`lane_and_score_are_rederived_per_tick_at_the_provider`（Speculative → Critical，分数随 lane 上升）、
`a_ready_payload_is_released_when_its_sector_is_evicted`（`StreamingTickBudget::new(4, 0, 0)` 让 Ready 不被提交，
下一 tick 空需求驱逐后 `retained() == 0`）。

- `cargo fmt -p prism_world -p prism_world_runtime -- --check`：通过。
- `cargo clippy -p prism_world --features scene_host --all-targets --no-deps --offline -- -D warnings`：
  本切片改动文件（`src/streaming_tick.rs`、`text/unit/streaming_tick.rs`、`src/lib.rs` 的导出行）
  **零告警**；仍失败的是**写集之外的既有告警**（如实列出、未修）：
  `src/scene_host.rs:1227` `collapsible_if`、`src/scene_host/regression_tests.rs:238-239`
  `field_reassign_with_default`、`src/scene_host/persistence_bridge.rs:543` `items_after_test_module`、
  `src/lib.rs:650` 与 `src/lib.rs:716` `unnecessary_qualification`（既有的内联 `mod tests` 内，非本切片新增）、
  `benches/world_tick.rs:35` `undocumented_unsafe_blocks`，以及依赖 `prism_ecs/src/reflect_bridge.rs:124` 的 `dead_code`。

## 8. 已知边界与取舍

1. **runtime 适配已落地（v0.2）**。`prism_world_runtime::StreamingCellIoAdapter`（任意 `CellIo` 后端）
   与 `AssetContainerStreamingIo`（`open_cell` + mmap 借用）都实现了本 trait，方向仍是 runtime → world。
   细节、错误对齐与实测数字见 `pkg/prism_world_runtime/docs/prism_world_io_preemption_zh.md`。
   真实抢占式 IO 的吞吐/延迟仍属 runtime 侧 的度量，不在本 crate 的测试范围内。
2. **不解析载荷**。`StreamingCellPayload` 只有 `sector` + 字节视图；驱动不做 schema 解码、不做资源驻留判定，
   只做字节计数与 FNV-1a 指纹。解码/驻留属 provider 与 `prism_scene` 的职责。
2.1 **区间读的语义由 provider 兑现**。驱动只保证「本 tick 把区间原样下发、不静默忽略」；
   真实后端若没有区间能力，必须显式报错或明确回退整 cell 并记账（runtime 侧的 `RangePolicy` 就是这两种策略），
   而不是由驱动猜。驱动侧没有「区间不可用」的降级路径，因为这属于 provider 能力查询，不属于 tick 策略。
2.2 **句柄的有效期是契约而非 RAII**。`release` 是显式的：驱动在提交成功、驱逐、取消、`payload` 取用失败
   这四条路径上都成对 release，但没有 `Drop` 兜底（`no_std` + 不持有 provider 借用）。
   若调用方自己实现 `StreamingCellIo`，必须保证「`poll` 交出的句柄最终被 `release` 或 `cancel`」，
   否则字节槽位会滞留。
2.3 **mmap 借用的可执行证据是几何证明**。断言 `payload.as_bytes().as_ptr() - range.start` 对两个不同 cell
   得到**同一个页对齐基址**，且该窗口长度为整段流；能证明「指向同一块页对齐映射」，但无法直接断言
   「落在 `mapped_bytes()` 区间内」——那个访问器是 `prism_asset_container` 的 `pub(crate)`，不在本次写集内。
   补一个 `pub fn mapped_bytes()` 即可把证据升级为区间包含，属后续一行改动。
3. **③ 每 tick 每令牌只 poll 一次**。这让「一 tick 的进度」有严格上界（提交上限 × 1 次完成），
   代价是完成粒度粗：真实 IO 一 tick 内完成多个请求时，剩余完成要等下一 tick 才回填。
   若要更细，可在 ③ 内部加「每 tick 每令牌轮询次数」预算，那是纯新增字段。
4. **驱逐即取消**。不在本 tick 需求集里的排队 sector 立即取消并记 `evicted`，不区分「优先级下降」
   与「不再需要」；语义简单、可断言，但会让「短暂离开视野又立刻回来」的 sector 重新从 age 0 开始。
5. **树候选由调用方给**。驱动只做排序与 `max_tree_commits` 截断，不自己在 ④ 里从
   `ledger.pending_invalidations()` 派生候选（那是 `reload_pending_cells_and_trees_atomic` 的语义）；
   这样「谁决定失效」留在调用方，驱动不重复。
6. **物理钩子是本地 trait，不引 physics crate**；钩子失败不回滚（§4.3），也不重试——物理侧的重同步
   应由钩子自身或下一 tick 的物理步决定。
7. **统计口径**。`payload_bytes` 只统计本 tick 提交的载荷字节，不是驻留总量；`persistence_snapshot`
   仍是每 tick 一个 `AppendOnlyLog` 快照，不做跨 tick 事务聚合。
8. **无 GPU、无线程**。整个驱动是单线程同步推进，IO 线程/抢占式 IO 全部在 trait 实现侧。

## 9. 与既有 API 的关系

引擎尚未发布，本次是**允许的破坏性变更**（v0.2）：

| 旧（v0.1） | 新（v0.2） | 破坏性 |
|---|---|---|
| `submit(&mut self, SectorId) -> Result<u64, E>` | `submit(&mut self, StreamingCellRequest) -> Result<u64, E>` | 是（参数类型） |
| `poll(&mut self, u64) -> Option<Result<StreamingCellPayload, E>>` | `poll(&mut self, u64) -> Option<Result<StreamingCellCompletion, E>>` | 是（返回值不再带字节） |
| `StreamingCellPayload { sector, bytes: Vec<u8> }` | `StreamingCellPayload<'a> { sector, bytes: Cow<'a, [u8]> }` | 是（新增生命周期参数） |
| —（无） | `payload(&self, handle) -> Result<StreamingCellPayload<'_>, E>` | 新增必需方法 |
| —（无） | `release(&mut self, handle) -> bool` | 新增必需方法 |

`reload_cells_and_trees_atomic` / `reload_pending_cells_and_trees_atomic` / `SceneEcsHost` 的 staging 原语
均未改动，驱动只调用。`lib.rs` 导出扩展到 `streaming_tick::{ByteRange, StreamingCellCompletion,
StreamingCellHandle, StreamingCellPayload, StreamingCellRequest, …}`；`Cargo.toml` 只加一条
`[[test]] name = "streaming_tick"`。不新增外部依赖，`Cargo.lock` 未变。驱动刻意**不**提供 `impl Drop`、
不持有 `&mut World` 之外的别名，因此不影响既有借用结构。

## 10. 多维质量评估（§12）

| 维度 | 结论 | 依据 |
|---|---|---|
| 性能 | 满足 | 每 tick 一次 `BTreeMap` 遍历 + 三次排序 O(n log n)，n = 单 tick 需求数；无哈希、无锁、无 panic 路径、无 `unsafe`；完成回填只搬 `Copy` 句柄，字节经 `Cow::Borrowed` 零拷贝测量（mmap 后端不复制） |
| 效果 | 满足 | 五阶段顺序、四种失败点（IO 提交、完成、原子提交、物理钩子）各有用例；`entity_count` 强断言排除半提交；无饥饿有证明 + 实测最坏 6 tick |
| 易用性 | 部分 | `tick` 一个入口就够用，配置/统计都是纯数据；代价是调用方要提供 `StreamingCellIo` 实现并自己维护 tree 候选（§8.5） |
| 易维护性 | 满足 | 五阶段各一私有函数，阶段边界即失败边界；模块头把失败原子性、无饥饿、确定性三段论证写成注释；`no_std`、无 `unsafe` |
| 易拓展性 | 满足 | 加 lane、加预算维度、加轮询预算都是加字段；runtime 适配已落地（§8.1），优先级映射策略可按后端替换（`StreamingPriorityMap`）；真接物理世界也只需实现 `StreamingPhysicsHook` |
| 易迭代性 | 满足 | 纯新增 API + 独立 design 文档；trait 面只有三方法，runtime 侧适配可独立演进而不动本 crate |
| 健壮性 | 满足 | 所有失败都 `Result` + 记录 + 有界退避；不手工回滚（避免补偿逻辑自身出错）；`MaxRetryBackoff` 限住失败 sector 的配额占用 |
| 安全 | 满足 | `#![forbid(unsafe_code)]` 全域；无 FFI、无外部字节解析；`completion.sector` 与 `payload.sector` 两处校验，错配被当作失败（并 release 句柄）而不是信任；借用由 `payload(&self, handle) -> …<'_>` 的签名约束，不靠 `unsafe` 自引用 |

取舍记录：本设计明确偏向**健壮性/确定性**（宁可每 tick 重排一次、宁可完成粒度粗一点，也要保证
「顺序可断言、失败零半提交、无饥饿可证明」），牺牲的是：完成回填的粒度（§8.3）、驱逐语义的细腻度（§8.4）、
以及句柄需要显式 release 的调用负担（§8.2.2）。借用的引入没有牺牲零拷贝：`Cow::Borrowed` 路径端到端
不复制字节（mmap 窗口直接可读），代价是接口从「返回值」变成「访问器 + 显式交还」——这是
`&mut self` + 借用 + `forbid(unsafe)` 三者同时成立时唯一自洽的形态。

## 11. 预取与份额分账（v0.1.0 增量）

§2–§10 描述的是「有需求才读」。本节补两层：world 侧的**推测预取**（策略：猜哪些 sector、猜多深、
什么时候让位）与 runtime 侧的**显式份额分账**（执行：谁能花多少字节、超限怎么拒）。两者都是纯增量，
不改变五阶段顺序，也不改变「④ 提交是唯一发布点」。

### 11.1 预取推导：只从已经发生的移动外推

| 参数 | 默认 | 作用 |
|---|---|---|
| `enabled` | `false` | 关闭时与增量前逐字段同构（不产生候选、不占队列、不参与让位） |
| `depth` | 3 | 沿趋势方向猜几个 sector |
| `trend_window` | 2 | 趋势窗口 = 最近几个 tick 的观察者位姿 |
| `max_submissions_per_tick` | 2 | 预取自己的每 tick 提交上限 |
| `max_in_flight` | 4 | 预取自己的在飞上限 |
| `max_queued` | 12 | 预取队列上限 |
| `max_bytes_per_tick` | 512 KiB | 预取每 tick 字节上限 |
| `bytes_per_sector` | 64 KiB | 无区间时的单 sector 估算（策略层不知道真实 cell 大小） |
| `hit_window_ticks` | 12 | 候选多久没被认领就算浪费 |
| `starvation_deadline` | 4 | 候选被抢占次数上限 / 晋升阈值 |

推导公式（`track_trend` → `trend_vector` → `derive_prefetch`）：

1. 每 tick 把 `config.observer.sector` 推入有界 FIFO，只保留最近 `trend_window` 个位姿（`window == 0` 时清空）。
2. 有符号方向 `trend = (sign(x_last − x_first), sign(y_last − y_first), sign(z_last − z_first))`，
   逐轴 `signum`，因此 `trend ∈ {−1, 0, 1}³`。
3. 候选 `c_k = observer + k · trend`，`k ∈ 1..=depth`，`level` 继承观察者；坐标用
   `saturating_mul` / `saturating_add`（不溢出、无 panic）。
4. 过滤：`trend == (0,0,0)` 时**一个候选都不产生**（无证据不猜）；已在 `demands` 或 `prefetch` 里的跳过；
   队列已达 `max_queued` 时 `skipped += 1` 并停止扩展（候选按 `k` 递增，停止即保序）。
5. 有效窗口 `effective_hit_window = max(hit_window_ticks, starvation_deadline)`：候选项存在超过该窗口
   仍未被真实需求认领，即判浪费并驱逐（取消在飞读 + 交还句柄 + `wasted += 1` + `bytes_wasted += bytes`）。

为什么用 `sign` 而不是线性外推：sign 只用「方向」，对速度变化不敏感（变速不改方向），也没有可调系数；
一次静止窗口立刻把趋势归零，停下时不会继续猜。反向、抖动轨迹下它会自然失效——§11.4 把失效量化了。

### 11.2 独立预算：三个上限都不与需求共用

| 上限 | 超限行为 |
|---|---|
| `max_submissions_per_tick` | 留队列，本 tick 不再提交（`slots = min(per_tick, max_in_flight − in_flight)`，为 0 直接返回） |
| `max_in_flight` | 同上：已有在飞数扣减后再算名额 |
| `max_bytes_per_tick` | 该候选**跳过而非 break**：按全序继续看下一个，保证「同预算、同顺序 → 同结果」 |
| `max_queued` | `skipped += 1` 并停止扩展队列 |

`admit_prefetch` 在 ② 里排在 `admit_io` **之后**：本 tick 的需求先拿 `max_io_submissions` 名额，预取只能
用剩下的。也就是说预取的名额从不占用需求的名额，配置再错也只影响自己。提交失败的候选直接
`prefetch.remove` + `failed += 1`，不无限重试——预算拒绝是 fail-closed，不是可恢复错误。

### 11.3 让位与无饥饿界

三个机制叠加：

1. **同 tick 让位**：`yield_prefetch_to_demands` 在 ① 里、`admit_io` **之前**运行。等待中的需求数
   `waiting` 取 `Pending && retry_at <= tick` 的条数；受害者取在飞且 `!promoted && preemptions <
   starvation_deadline` 的候选，按 `(Reverse(distance), sector, token)` 升序取前 `waiting` 个，逐个
   `io.cancel(token)`，只有 cancel 成功才计 `preempted`。释放的名额在**同一 tick** 的 ② 就能用。
2. **采纳而非重读**：需求命中的候选被 `prefetch.remove` 后**整体转移**成 `DemandEntry`（`state` /
   `token` / `handle` / `failures` / `age_ticks` 全部带过去），所以「在飞」直接变成需求读，「已 Ready」
   甚至能在**同一 tick 的 ④** 发布。
3. **有限抢占次数**：`age_ticks` 每 tick +1，`promoted = age_ticks >= starvation_deadline`，而受害者
   过滤条件含 `!promoted`，所以一个候选被抢占的次数上限就是 `starvation_deadline`；此后它免疫。

界（三条都成立，且都写进了测试）：

- **需求侧界不变**：仍是 `deadline + ceil(N / max_io_submissions) + L + 1`（§5.2）。预取能占用的只是
  provider 名额，而 ① 的让位在 ② 之前完成 → 需求因预取而多等**至多 1 个 tick**，且这一步发生在原界
  的余量内；实测突发 Critical 在 `burst + 2` 内首提交。
- **预取不饿死**：一个候选被抢占 ≤ `starvation_deadline` 次，之后晋升且不再被抢占；配合 `max_queued`
  与「每 tick 从队头服务」，最坏等待 `starvation_deadline + ceil(max_queued / max_submissions_per_tick)`
  = `StreamingPrefetchConfig::service_bound_ticks()`（默认 4 + 6 = 10）。
- **provider 不泄漏**：cancel 与 release 成对调用；过期用例断言 `io().inflight == 0 && retained() == 0`。

不成立的条件（如实记录）：provider 若对 `cancel` 返回 `false` 且永不完成，名额就不会释放——这是 §5.2
已有的 provider 契约前提，本层不隐藏它（`cancel` 返回 false 不计 `preempted`）。

### 11.4 命中率与每 tick 快照

两种命中都算命中，但分开计：

- `adopted_in_flight`：需求到来时候选还在飞，token 被转移 → 省一次提交；
- `adopted_ready`：需求到来时 payload 已在手 → 省整轮 IO，且当 tick 可发布；
- `wasted`：超过 `effective_hit_window` 未被认领。

`StreamingPrefetchSnapshot` 同时给累计量与**每 tick 份额使用**：`submissions_this_tick` /
`bytes_this_tick`，以及生效上限 `max_submissions_per_tick` / `max_in_flight` / `max_bytes_per_tick`。
`hit_rate_basis_points()` = `hits / issued`（`issued == 0` 返回 `None`，与「0% 命中」区分），
`waste_rate_basis_points()` 同理。`StreamingTickStats` 另有逐 tick 的
`prefetch_candidates` / `prefetch_submitted` / `prefetch_completed` / `prefetch_hits` / `prefetch_wasted`
/ `prefetch_preempted`（`Vec<SectorId>`，有序）与队列深度 `prefetch_pending` / `prefetch_in_flight` /
`prefetch_ready`。

实测（`prefetch_hit_rate_falls_as_the_guess_gets_deeper`、`..._collapses_on_a_reversing_or_erratic_trajectory`，
内存 provider 延迟 0、`hit_window = 3`、16 tick、每 tick 只需求观察者自身 sector）：

| 轨迹 | depth | issued | hits | wasted | 命中率 |
|---|---|---|---|---|---|
| 匀速 +x | 1 | 15 | 14 | 0 | 9333 bp = 93.3% |
| 匀速 +x | 2 | 16 | 14 | 0 | 8750 bp = 87.5% |
| 匀速 +x | 3 | 17 | 14 | 0 | 8235 bp = 82.4% |
| 匀速 +x | 4 | 30 | 14 | 12 | 4666 bp = 46.7% |
| 匀速 +x | 5 | 32 | 14 | 13 | 4375 bp = 43.8% |
| 匀速 +x | 6 | 34 | 14 | 14 | 4117 bp = 41.2% |
| 每 4 tick 反向 | 2 | 19 | 11 | 6 | 5789 bp = 57.9% |
| 固定错步轨迹 | 2 | 24 | 6 | 14 | 2500 bp = 25.0% |

读法（三条都是实测结论，不是估计）：

1. 深度超过 `hit_window` 后命中率断崖：候选在窗口内没等到需求就被判浪费，随后**每个窗口重新下发一次**
   （`issued` 17 → 30），`bytes_wasted` 从 0 涨到 786432 B。即「猜得比窗口更远」不是无成本的多猜，
   而是重复读同一 sector。
2. 反向轨迹把命中率从 87.5% 压到 57.9%，浪费 0 → 6：一半猜测指向错误方向，正是 sign 模型该失败的场景。
3. 错步轨迹只剩 25.0%：固定模式的噪声对单步外推是致命的。

`hit_window` 因此是这两条曲线的折中：窗口越大，深度大时越不容易误判浪费，但被浪费的 payload 保留越久
（内存 + 句柄）。默认 12 偏保守。

### 11.5 让位与预算的实测

- `prefetch_yields_to_a_critical_burst_inside_the_declared_bound`：两个 tick 把 provider 占满
  （`CappedIo` 容量 2、`latency = 1`），随后观察者停住（趋势归零 → 不再产出候选）并突发 Critical 需求。
  断言 `preempted >= 1`、`preempted <= 4`（= `starvation_deadline`）、首提交在 `burst + 2` 内、
  突发后继续移动仍能下发（`issued` 继续增长 = 不饿死）。
- `prefetch_respects_its_byte_and_in_flight_budgets`：`max_bytes_per_tick` 只够一个候选时本 tick 只下发一个，
  其余留队列。
- `expired_prefetch_candidates_are_counted_as_waste`：静止 + 过期 → `wasted == 2`、`hit_rate == Some(0)`、
  `waste_rate == Some(10000)`、`io().inflight == 0 && io().retained() == 0`。

### 11.6 关闭语义与破坏性

`StreamingPrefetchConfig::DEFAULT` 是 `enabled: false`：不配置就与增量前逐字段同构。
`StreamingTickConfig::new(observer, rules, budget)` 三参数签名不变，新字段取默认值；需要预取时用
`StreamingPrefetchConfig::new(depth, trend_window, max_submissions, max_in_flight)` + builder，再
`StreamingTickConfig::with_prefetch`。`set_config` 关掉预取时会顺带 `clear_prefetch()`（取消在飞读 + 交还
句柄），避免「开关一关、provider 名额漏着」。

破坏性：`StreamingCellRequest` 加了私有字段 `prefetch`（只经 `with_prefetch` / `prefetch()` 访问），
构造仍走 `new`，源码兼容；`StreamingTickConfig` 与 `StreamingTickStats` 加了公开字段，**用结构体字面量**
构造它们的代码会编译失败（本 crate 内只有 `tick()` 一处，已同步）。

### 11.7 确定性

- 候选集合来自 `BTreeMap` + 全序，让位受害者来自全序 `(Reverse(distance), sector, token)`；
  无哈希迭代序、无随机、无时钟；
- 趋势窗口是有界 `Vec`，`while len > window { remove(0) }`，与 tick 数无关；
- 所有新计数是 `u64` + `saturating_add`，不回绕；
- `prefetch_counters_are_deterministic_across_runs`：同一 16 tick 轨迹跑两遍，逐字段比较
  `StreamingPrefetchSnapshot`（含 `issued/hits/wasted/preempted/failed/skipped/bytes_*`）与每 tick 的
  `prefetch_*` 向量。

runtime 侧的份额分账见 `pkg/prism_world_runtime/docs/prism_world_streaming_share_ledger_zh.md`。

## 12. 帧工作量预算与确定性降级（v0.1.0 增量 2）

§5.1 的 `StreamingTickBudget` 是**队列长度**预算（每帧最多提交几次 IO、提交几个 cell/树），它约束「参数」，
不约束「一帧实际干了多少活」：一次 `submit` 背后可能是 4 KiB 也可能是 4 MiB，一棵树的数量取决于模板。
本增量在它之上加一层**帧工作量预算**：一帧的流式工作量按可数的 work 单位设上限，超限时按固定优先级把
剩余工作确定性推迟到下一帧，而不是让一帧无界膨胀。

### 12.1 为什么是 work 单位而不是墙钟

墙钟时间不能保证确定性：同输入两次运行耗时不同，降级点就会漂移，「同场景两遍逐字段相同」立即失效。
因此预算只以 §12.2 的五个**可精确计数**的维度表达；provider 的解码耗时只在 `DECODE_BYTES_PER_UNIT`
（64 KiB/单位）这一个固定换算里被近似，换算本身是常量，不随时钟变化。

### 12.2 维度与单位

| 维度 `StreamingWorkDimension` | `StreamingWorkUnits` 字段 | 一次工作 = |
| --- | --- | --- |
| `Io` | `io_units` | 一次 `submit`（需求读与预取读各算一次） |
| `Bytes` | `decode_bytes` | 发布一个 cell 时实测的载荷字节（`io.payload(handle).len()`） |
| `Cells` | `cell_commits` | 发布一个 cell |
| `Trees` | `tree_units` | 进入事务的一棵候选树（口径是 stage 实例数，与 `NestedSpawnLimits` 一致） |
| `Physics` | `physics_touches` | 提交触发的物理钩子接触（每个已发布 cell/tree 记一次） |
| `Total` | `total_weight()` | `io + ceil(bytes/64KiB) + cells + trees + physics` |

第三个常量是 `DECODE_BYTES_PER_UNIT = 64 * 1024`；`Total` 是**池化**上限，与逐维上限同时生效
（逐维先判、再判池化，任一不过即拒绝）。`StreamingFrameBudget` 六字段与之对应，`UNBOUNDED`（全
`u64::MAX`，也是 `Default`）表示沿用旧行为，`ZERO` 表示「本帧什么也不做，只推迟」。

### 12.3 降级阶梯（固定顺序）

超预算时按下面固定顺序保证，靠后者先被牺牲：

1. **Commit 阶段要发布的 cell**（读者马上能看到的解析结果）；
2. **Physics 接触**（提交的后果，因此物理上限反过来约束提交规模，见 §12.4）；
3. **Demand 读**（下一帧还要用，但本帧已经不再产出可见结果）；
4. **Speculative 预取**（纯猜测，最先让位）。

实现上**没有新增 phase**：`plan_frame()` 在 phase ①（Demand）与 phase ②（IoAdmission）之间运行，
只做记账与选批，`StreamingTickPhase::ORDER` 仍是 `[Demand, IoAdmission, Completion, Commit, Physics]`。
选择「计划先行、记账在阶段内」而不是「新加一个 Budget 阶段」，因为新阶段会改变既有 `ORDER` 的可观察语义
（`StreamingTickStats::phases` 逐帧比较），而预算只是「本帧少做一点」，不该是新的阶段。

### 12.4 记账时机：只有真的做了才计

- phase ① 之后 `plan_frame()` 按调度键顺序给候选 cell 逐条 `try_charge(cell + bytes + physics)`，
  成功的进本帧提交批次；被拒的只记 `deferred_commit_cells`，`retry_at = tick + 1`，**不改**
  `failures`/`state`（预算推迟不是错误，不能触发退避，否则预算一紧就永久降速）。树同理。
- phase ② 每次 `submit` 前 `try_charge(io_read())`；提交失败（provider 拒）**退款**，因此
  `used.io_units` 恒等于本帧**真正到达 provider** 的读数量。
- phase ④ 提交时把同帧新完成、但没进计划的 cell 用剩余预算补进来（仍受 `max_cell_commits` 截断）；
  若 `measure_ready_payloads` 在测量阶段淘汰了某个已计费 cell，或事务整体失败，则逐条 `release`
  退款——**`used` 只统计真正发布出去的工作**。
- 字节维度在**发布时**计费（实测载荷长度），不在回填时计费：回填阶段若因预算挡住已完成载荷，
  就得把 provider 的 payload 槽位挂起等待，反而可能饿死 provider；预取字节另有
  `StreamingPrefetchConfig::max_bytes_per_tick` 自己的上限，两个口径不重叠。
- 物理接触是提交的**后果**：`max_physics_touches` 小于本帧提交足迹时，被拒的是那次提交本身
  （阶梯第 1 级先于第 2 级失败），因此 `used <= limit` 在物理维度上不可能被突破。

### 12.5 不变量

1. `submitted == completed + cancelled + failed + pending`（`StreamingCellIoStats`，每帧断言）；
2. `is_balanced()`（`StreamingCellIoStats` 与 `StreamingShareSnapshot` 各自）在排空后成立；
3. 单帧不产生部分提交：`plan.cells` 与 `plan.trees` 仍走一次
   `reload_cells_and_trees_with_updates_atomic`，cell/树依旧单点原子发布；
4. `StreamingTickPhase::ORDER` 逐帧恒等（预算不新增阶段）；
5. 确定性：延迟顺序只由 `sort_key`（`promoted↓, priority↓, age↓, sector↑`）与预取
   `(distance↑, sector↑, token↑)` 决定，无哈希序、无时钟、无随机；同输入两遍 `StreamingTickStats`
   逐字段相同，**含** `frame.deferred_*` 与 `deferrals` 的 cause 序列。
6. 每个被推迟的实体都在 `demands`/`prefetch` 里保留，`retry_at` 只推一帧，因此「推迟」不吞工作：
   预算放开后必然在有限帧内完成（实测见 §12.9）。

### 12.6 极端配置

- `StreamingFrameBudget::ZERO`（含 `max_io_units = 0`）：本帧零提交、零发布，`used.is_zero()`，
  `deferred_demand_reads` 每帧等于需求数，`budget_pressure() == 100`，`commit_attempted == false`；
  队列不丢（`queued_pending` 逐帧不变），放宽预算后全部完成。
- **小于一个不可分单位**（例如池化上限 2 而单 cell 需要 3 单位）：不是「丢一半」，而是**整条卡住**——
  `used.io_units == 1` 但 `deferred_commit_cells == 1`，此后每帧 `used.is_zero()`、
  `queued_ready == 1`、`retained() == 1`，`budget_pressure() == 100` 明确暴露配置不可行；
  上限升到 3 后一帧内提交，`used_of(Total) == 3`。这正是「不做部分提交」的代价，也是它可观测的方式。
- `UNBOUNDED`：与未引入本能力时逐帧一致（`budget.is_unbounded()`、所有 `saturation()` 为 `None`、
  `budget_pressure() == 0`、`deferred == 0`），既有 23 个 tick 测试零改动通过。

### 12.7 可观测

`StreamingTickStats` 新增 `frame: StreamingFrameSnapshot`（每帧刷新，`tick` 与 `stats.tick` 一致）：

- `used_of(dim)` / `limit_of(dim)` / `deferred_of(dim)`（`Total` 聚合、`Io` 为需求+预取、
  `Bytes`/`Cells` 取 `deferred_commit_cells`、`Trees` 取 `deferred_commit_trees`、`Physics` 取两者之和）；
- `saturation(dim) -> Option<u32>`：基点（`used * 10000 / limit`），无界时 `None`；
- `budget_pressure() -> u8`：该维度有推迟即 100，否则 `min(100, used*100/limit)`（`limit` 为 0 或无界记 0），
  取六维最大值——一个 0..=100 的「本帧有多挤」标量，可直接进 HUD/遥测；
- `deferred_demand_reads` / `deferred_prefetch_reads` / `deferred_commit_cells` / `deferred_commit_trees`；
- `StreamingSectorDeferral` 新增 `cause: StreamingDeferralCause`
  （`Provider` / `LaneShare` / `PayloadMismatch` / `FrameBudget(dim)` / `Commit`），
  于是「为什么这帧没做完」可从 stats 直接分辨；`StreamingTickStats::lane_share_denied` 单列分账拒绝数。

### 12.8 与 runtime lane 分账的协作

帧预算与 `StreamingShareBudget` 是两套独立拒绝源，不能互相冒充：

- `StreamingCellIo` 新增**带默认实现**的 `classify_submit_error(&self, &E) -> StreamingIoDenial`
  （`LaneShare` / `Other`）。adapter 把 `StreamingCellIoAdapterError::ShareExceeded { .. }` 映射为
  `LaneShare`，于是驱动能把「分账拒绝」记成 `LaneShare` + `lane_share_denied`，而不是帧预算推迟；
- 提交失败一律**退款**：分账拒绝的读不占帧预算（`used_of(Io)` 不涨），帧预算推迟的读不产生分账
  拒绝（`share.rejected` 不涨）。两侧各自的「已授予/已发布」恒等式因此都成立，分账不会把帧预算
  推迟的工作当泄漏，帧预算也不会把分账拒绝记成自己的 `deferred_*`。
- 量级差异被如实暴露：分账拒绝是**永久性**拒绝（本帧无额度，下帧看额度），帧预算推迟是**本帧**推迟
  （下帧重试且优先级不变），两者在 `budget_pressure()` 上的表现也不同（前者不抬 pressure）。

### 12.9 实测（`CARGO_TARGET_DIR=/private/tmp/prism-t-fb`，debug info/incremental 关闭，jobs=2）

- 预算生效 + 无饥饿：6 个 sector 持续加压、`StreamingFrameBudget::new(u64::MAX, 2, 64, 2, 4, u64::MAX)`、
  共 12 帧。每帧 `used_of(dim) <= limit_of(dim)`、`phases == ORDER`、`committed.len() <= 2`；
  12 帧内 6 个 sector 全部至少提交一次（最坏首提交帧 ≤ 12，界内），排空后 `retained() == 0`、
  `served_bytes == submitted * 4`（测试载荷 4 字节）。
- 确定性：同一场景（预算 `new(u64::MAX, 2, 12, 2, 1, 3)`、5 帧）正序跑一遍、重复跑一遍、逆序跑一遍，
  三份 `Vec<StreamingTickStats>` 逐字段相等（含 `deferred_*` 与 `deferrals` 的 `cause`）；所有 cause 均为
  `FrameBudget(_)`，且至少一条 `FrameBudget(Io)`。
- 不变量：`ZERO` / `new(3,1,4,1,1,1)` / `UNBOUNDED` 三种预算各 8 帧，每帧
  `used <= limit`、`phases == ORDER`、`queued_pending + queued_in_flight + queued_ready ==
  demand_count() + committed.len()`；`UNBOUNDED` 时全部提交且 `retained() == 0`。
- `limit = 0`：3 帧内零提交、`deferred_demand_reads == 3`、`budget_pressure() == 100`、
  `queued_pending == 3`、`submit_attempts` 为空；`set_config(UNBOUNDED)` 后 8 帧内 3 个 sector 全部提交。
- 极限配置：`UNBOUNDED` 3 个 sector 首帧全部提交、`saturation()` 全 `None`、`pressure == 0`；
  1 单位池化上限的 4 帧里 `reads == 4`、`served_bytes == 16`、`retained == 4`、`cell_commits == 0`、
  `used_of(Total) <= 1`（只推迟、不吞、不部分提交）。
- 与分账共存（world 侧）：同一驱动、同一队列，帧 1 让 `served` 读占满唯一 IO 槽；帧 2 只需求被分账拒绝的
  sector → `lane_share_denied == 1`、`used_of(Io) == 0`（退款）、`deferred == 0`、`pressure == 0`、
  cause 为 `LaneShare`；帧 3 两者同时需求 → `served` 抢到槽、`deferred_demand_reads == 1`、
  cause 为 `FrameBudget(Io)`。
- 与分账共存（runtime 侧，`pkg/prism_world_runtime/text/unit/streaming_io_adapter.rs` 增量 2 项）：
  ①五个 sector、分账四路额度全 0 时连续 2 帧共 10 次 `LaneShare` 拒绝、`used_of(Io) == 0`、无帧推迟，
  随后把帧 io 上限收到 1、分账恢复 `DEFAULT`：每帧 1 个读、4 条帧推迟、`budget_pressure() == 100`，
  `share.rejected` 停在 10 不再增长；②两者全部放开后 5 个 sector 全部提交、`retained == 0`、
  全程 `share.is_balanced()` 与 `submitted == completed + cancelled + failed + pending`。

## 13. HLOD 层级与 cell 的统一调度（v0.2 增量 3）

### 13.1 缺口：两个请求域，一个提交入口

在这一切片之前，世界流式里有两套互不相识的请求：

- `StreamingTickDriver` 只认 `SectorId`：需求派生 → IO 准入 → 完成回填 → 提交 → 物理；
- `HlodStreamingSelector::plan` 只产 `HlodStreamingRequest`（`HlodUrgency` 四级、`deadline_tick`、`work`），
  自己算完四项预算就把结论写进 `HlodStreamingState`，没有任何人消费它的请求集合。

于是同一帧里两个域各自花自己的预算、各自说自己「做完了」，但**只有一个真正的提交点**
（`reload_cells_and_trees_atomic`）——两个域都要落在这个点上，否则一帧会有两次资源发布，
失败原子性随之失效。

本切片把两域合成**一次准入**：一个池、一个排序、一份准入记录、一个提交点。公开入口是
`StreamingTickDriver::tick_with_hlod(demanded, candidates, HlodTickInput { view, clusters }, limits, hook)`；
旧入口 `tick(demanded, candidates, limits, hook)` 等价于传入 `HlodTickInput::EMPTY`，签名与语义都不变。

### 13.2 数据流与阶段映射（不新增阶段）

HLOD 完全骑在既有五阶段上，**没有新阶段**，理由是 `StreamingTickPhase::ORDER` 是已发布契约
（既有测试 `tick_runs_the_five_phases_in_order` 断言 `stats.phases == ORDER`），而 HLOD 不引入新的
失败点：它唯一的副作用（账本采纳）挂在既有 `commit` 的原子性上，不需要自己的提交阶段。

| 阶段 | sector 侧 | HLOD 侧（本切片） |
|---|---|---|
| ① `Demand` | 趋势外推、需求派生、预取让位 | `HlodTickSection::draft(tick, input)`：**克隆**已发布账本 → 应用上一帧登记的完成事件（`mark_ready`）→ 在克隆上跑 `selector.plan` → 把计划里的 `Load` 合并进重试队列、`Release` 出队 → 重算 `promoted` |
| ② `IoAdmission` | 需求读 + 预取的准入 | `admit_unified`：sector 报价与 cluster 报价**同池同排序**一次过；切换信用先于任何读预留 |
| ③ `Completion` | 完成回填、队列计数 | `count_hlod`：按**已发布**账本统计 `ready_levels` / `displayed_clusters` / `gap_frames` |
| ④ `Commit` | 一次 `reload_cells_and_trees_atomic` | 提交成功后 `publish_hlod(draft)`（draft 升为已发布账本、`epoch += 1`）；失败则 `release_hlod_switch` 退款，draft 丢弃 |
| ⑤ `Physics` | 物理钩子 | 不变 |

关键点有三个：

1. **draft 只在 ④ 之后落地**。①②③ 摸到的都是克隆；任何阶段失败（含 ② 的 Strict 拒绝、④ 的
   `SceneReloadError`）都不改 `HlodTickSection` 的状态、队列与累计量。这就是「一帧要么全做、要么全不做」
   在树侧的对应物，也是 cell 与树同点提交的前提。
2. **上一帧的完成事件在下一帧 ① 才被采纳**。provider 报「这个 level 已就绪」时本帧已经提交过，所以
   事件入 `completions`（有序去重、二分插入），下一帧 ① 生效；若把 `mark_ready` 直接写进已发布账本，
   ③ 的计数就会与④的提交不一致。
3. **被拒的 load 进专属重试队列**。`plan()` 视 `HlodAssetState::Requested` 为「已请求」不再重复请求，
   所以外层池拒绝掉的 load 若只丢掉报价就会永久泄漏；`HlodTickSection::queue`（`BTreeMap<(cluster_id, level), HlodLoadEntry>`）
   每帧重新报价，直到被准入或计划撤销。

### 13.3 统一优先级与截止期

两个域折算到同一个排序元组，一个元组定一切：

```
sort_key = ( Reverse(promoted), Reverse(priority), deadline_tick, TickRequestId )
```

- `priority`：sector 取 `StreamingLane::rank()`（Critical 3 / Near 2 / Speculative 1）；cluster 取
  `HlodUrgency::priority()`（Critical 3 / Crossfade 2 / Prefetch 1 / Release 0）。两个域都落在 `0..=3`，
  于是「谁更急」跨域可比，不需要人为换算表。
- `deadline_tick`：sector 取 `retry_at`（被推迟的读自带重试帧），cluster 取 `request.deadline_tick`
  （`tick + config.grace_ticks(urgency)`，释放为 `tick`）。截止期早的先走。
- `promoted`：两个域都用**饥饿标记**——等待超过 `starvation_deadline`（sector 用
  `StreamingDemandRules::starvation_deadline`，cluster 用 `HlodTickConfig::starvation_deadline`）就置位，
  置位者排在所有未置位者之前。这是无饥饿的有界证明：任何请求最多被抢「非置位者」有限次。
- `TickRequestId` 的 `Ord` 就是跨域同分时的**身份破平**，且**变体顺序即策略**：`Sector` 排在 `Cluster` 之前。
  理由写在类型上——sector 读已经进了 IO 管线，丢掉要付一次取消往返；cluster load 还只是账本里的一条意图。
  于是「Critical 读 vs Critical load」有确定答案，而不是靠谁先被构造。

### 13.4 共享总池的记账规则

一个 `TickPool`，容量 `TickAdmissionBudget::capacity_units`，单位成本
`with_unit_costs(sector_read_units, load_units, switch_units)`（默认 1/1/1）。记账规则（与 `retained()==0`
这条断言一一对应）：

| 事件 | `spent` | `retained` | 其它 |
|---|---|---|---|
| 准入（`try_reserve` 成功） | `+= units` | `+= 1` | `granted += 1` |
| 拒绝（`try_reserve` 失败） | 不变 | 不变 | `denied += 1`，只记 `denied` |
| 读被提交（`consume`） | 不变 | `-= 1` | 该单位本帧已消费 |
| 读被帧预算/提交错误推迟（`release`） | `-= units` | `-= 1` | 全额退款 |
| load 交接（无后续动作） | 不变 | 保持占用 | 本帧信用覆盖交接窗口 |
| 切换已提交（`consume`） | 不变 | `-= 1` | 切换完成 |
| 提交失败（`release(credit)`） | `-= credit` | `-= 1` | 切换未发生 |
| `rollback`（仅 Strict） | `= 0` | `= 0` | `rolled_back += 原 retained` |

三条不变量：

1. **切换信用先预留**。`hlod_switch_credit = switches * switch_units` 在任何 sector 读之前占池，否则一帧
   里几十个读会把切换挤掉，而切换失败意味着「要显示的 level 没显示」——比读晚一帧严重得多。
2. **拒绝只动 `denied`**。`try_reserve` 失败路径不写 `spent`/`retained`，于是「被拒前后账本逐位不变」
   是结构性的，不靠调用方记得回滚。
3. **谁消费谁记账**。`admit_io` 按**准入顺序**（不是 `BTreeSet` 顺序）遍历被准入的 sector，成功即
   `consume`、帧预算或提交失败即 `release(units)`；这条曾经被 `BTreeSet` 迭代顺序破坏过
   （`frame_budget_caps_every_dimension_and_finishes_the_work` 因读序变化而红），所以 `AdmissionOutcome.sectors`
   是 `Vec<SectorId>` 而非集合。

`TickAdmission::Strict` 与 `Defer` 的区别只在越界时：`Defer` 把越界项记为
`TickDeferralCause::PoolExhausted { required, remaining }` 继续走完报价表（尽量多做事）；
`Strict` 立刻 `rollback()` 并让本帧在 ② 失败（`StreamingTickFailure { phase: IoAdmission }`），
一次 IO 都不提交。两者共用同一个池与同一份报价表，所以「宽松时能做完的事，严格时一行都不做」是可测的。

### 13.5 不变量与证据

四个不变量在本切片都有可执行证据（`pkg/prism_world/text/unit/streaming_tick.rs`，新增 7 项）：

1. **每帧一次统一提交入口**。`sector_and_cluster_share_one_admission_order`：同一帧里一个 cell 需求与
   一个 cluster load 竞争，`stats.admission.len() == 2`、两项都 `Admitted`、`stats.submitted == vec![sector(0)]`
   （IO 提交只有一条）、`stats.hlod.loads_admitted == 1`（load 是同一次准入的交接，不是第二次提交）。
2. **被推迟的请求可解释**。`TickDeferralCause`（`PoolExhausted { required, remaining }` / `InFlight` /
   `Backoff { retry_at }`）+ 逐条 `TickAdmissionRecord` + `TickDeferralTotals { pool, in_flight, backoff }`，
   并镜像到 `stats.hlod.deferred`；sector 侧另有 `StreamingDeferralCause::SharedPool`。
   `a_pool_that_fits_one_request_admits_exactly_one`：容量 1、两项各 1 单位 → 恰好一个 GO，
   另一个 `Deferred(PoolExhausted { required: 1, remaining: 0 })`，`admission_deferrals.pool == 1`、
   `hlod.deferred.pool == 1`、`pool.spent == 1`、`pool.retained == 0`，且被拒的 load 仍在队里
   （`queue.len() == 1`、`state == Pending`）——拒绝不等于丢失。
   `a_deferred_read_is_explained_by_the_load_that_won_the_pool`：同一个池的反方向，读被换成
   `StreamingDeferralCause::SharedPool`、`retry_at == 2`、`submitted` 为空、`queued_pending == 1`。
3. **HLOD 降级不空档在 driver 层仍成立**。`hlod_keeps_a_ready_level_on_every_driver_frame`：先种子化
   level 0，三帧分别「不做事 / 请求 level 1 但保持显示 level 0 / 完成事件到达后切换」，
   每帧 `hlod.gap_frames == 0` 且 `ready_levels >= 1`；切换后 `ready_levels(11) == vec![0, 1]`
   （level 0 作为淡出伙伴被保留）、`hlod_totals().switches == 1`、`gap_frames == 0`。
   注意第三帧 `ready_levels == 1` 与 `switches == 1` 同帧出现：③ 数的是**已发布**账本（仍是 level 0），
   ④ 之后才换成 level 1——两句话说的是同一帧，渲染器全程没有空隙。
4. **总预算 fail-closed**。`strict_admission_fails_closed_before_the_first_submission`：容量 1 + Strict →
   帧失败于 `IoAdmission`，`phases == [Demand, IoAdmission]`、`submitted`/`committed`/`committed_trees` 全空、
   `pool.retained == 0`、`pool.spent == 0`、`pool.rolled_back == pool.granted == 1`、
   `driver.pool()` 与快照一致、`driver.io().submit_attempts.is_empty()`（一次都没提交）、
   `driver.hlod().state()` 与 `hlod_totals()` 逐字段不变、`hlod_display_level(7) == None`、
   `hlod_queue()` 为空、`hook.calls == 0`（⑤ 没跑）。
5. **确定性**。`unified_tick_is_replay_identical_and_input_order_independent`：两张 cluster 表（id 3 与 9）
   与两条需求，正序跑 3 帧、重放 3 帧、把 cluster 表和需求表**都逆序**再跑 3 帧，三份
   `Vec<StreamingTickStats>` **逐字段相等**（`StreamingTickStats` 是 `Eq`，比较含 `admission` 记录、
   `deferrals` 的 cause、`hlod` 的 digest 与计数）；同时断言这份相等不是空的（每帧
   `admission.len() >= 2`、至少一帧 `loads_admitted > 0`、至少一帧 `plan_adopted`）。
   实现侧只用 `BTreeMap`/`BTreeSet`，报价表显式 `sort_unstable_by_key(sort_key)`，无 `HashMap` 迭代、
   无时钟、无随机数。

### 13.6 公开 API 增补

| 项 | 语义 |
|---|---|
| `StreamingTickDriver::tick_with_hlod(demanded, candidates, HlodTickInput, limits, hook)` | 统一入口；`tick(..)` 传 `HlodTickInput::EMPTY` |
| `HlodTickInput { view: HlodView, clusters: &[HlodStreamingCluster] }` / `EMPTY` | 本帧的 HLOD 视图与簇表（借用，零拷贝） |
| `HlodTickConfig { enabled, selector: HlodStreamingConfig, load_units, starvation_deadline }` | HLOD 侧策略；`DISABLED` 为默认 |
| `TickAdmissionBudget { capacity_units, sector_read_units, load_units, switch_units, admission }` | 共享总池；`UNBOUNDED` 为默认（不改变既有行为） |
| `TickPool` / `TickPoolSnapshot` | 池本体与逐帧快照（`spent`/`retained`/`granted`/`denied`/`rolled_back`） |
| `TickAdmissionRecord { source, id, priority, promoted, deadline_tick, units, decision }` | 逐项准入记录（`stats.admission`） |
| `TickAdmissionDecision` / `TickDeferralCause` / `TickDeferralTotals` | 决策与拒绝原因、聚合计数 |
| `HlodTickStats` / `HlodTickTotals` | 逐帧与累计 HLOD 统计（`plan_digest`、`switches`、`gap_frames`、`loads_*`、`queued`/`in_flight`、`deferred`） |
| `HlodTickSection` / `HlodLoadEntry` / `HlodLoadState` | 已发布账本 + 重试队列（`hlod()`/`hlod_mut()`/`hlod_queue()`/`hlod_display_level()`/`hlod_totals()`） |
| `StreamingDeferralCause::SharedPool` | 新增变体：读被 HLOD load/切换拿走最后一个单位 |

### 13.7 已知边界与取舍

1. **HLOD 侧的 `HlodAdmission::Strict` 与池的 `TickAdmission::Strict` 是两个开关**。前者在 `plan()` 内
   拒绝并让 `draft` 带 `plan_error`（本帧不采纳计划，但仍可提交 cell），后者在池越界时让整帧失败。
   两者语义不同，故意不合并：一个是「计划不可信」，一个是「预算不成立」。
2. **load 的信用在本帧不回收**。交接语义下驱动不知道 provider 何时持有它，所以单位占用到帧末；
   严格说这是「本帧已花费」，而不是泄漏——下一帧重新开池。
3. **`HlodTickSection::seed_ready` 是宿主入口**。首帧之前谁把初始 level 置为就绪由宿主决定（测试里直接调），
   驱动不替宿主猜初始显示级别；不种子化时首帧会按 `Critical` 请求，表现仍是「先加载再显示」。
4. **`gap_frames` 只数「显示中但零就绪」**。未显示过的簇不算空档（它还没开始显示，谈不上空隙）。
5. **一个提交点仍是硬约束**。HLOD 的树提交与 cell 提交共用 `reload_cells_and_trees_atomic`，所以
   本切片没有引入独立的树提交路径——代价是 HLOD 的切换必须等 cell 侧同一帧的提交结论。

### 13.8 实测（`CARGO_TARGET_DIR=/private/tmp/prism-t-hlodic`，debug info/incremental 关闭，jobs=2）

- `cargo test -p prism_world --offline`（默认特性）：`--lib` **6 passed / 0 failed**，doc-tests 0。
- `cargo test -p prism_world --features scene_host --offline`：`--lib` **52 passed**、`--test scene_transaction`
  **21 passed**、`--test streaming_tick` **37 passed**（既有 30 + 本次 7），合计 **110 passed / 0 failed**。
- 7 项新测试：`sector_and_cluster_share_one_admission_order`、`a_critical_cluster_load_outranks_a_speculative_read`、
  `a_pool_that_fits_one_request_admits_exactly_one`、`a_deferred_read_is_explained_by_the_load_that_won_the_pool`、
  `hlod_keeps_a_ready_level_on_every_driver_frame`、`strict_admission_fails_closed_before_the_first_submission`、
  `unified_tick_is_replay_identical_and_input_order_independent`。
- `cargo fmt -p prism_world -- --check`：通过。
- `cargo clippy -p prism_world --all-targets --no-deps --offline --features scene_host -- -D warnings`：
  本切片改动文件（`src/hlod_tick.rs`、`src/streaming_tick.rs`、`text/unit/streaming_tick.rs`、
  `src/lib.rs` 的两段导出）**零告警**；仍失败的是**写集之外的既有告警**（如实列出、未修）：
  `src/lib.rs:663` 与 `src/lib.rs:729` `unnecessary_qualification`（既有内联 `mod tests` 内）、
  `src/scene_host/persistence_bridge.rs:543` `items_after_test_module`、
  `src/scene_host/regression_tests.rs:239` `field_reassign_with_default`、
  `src/scene_host.rs:1227` `collapsible_if`；不带 `scene_host` 时另有 `benches/world_tick.rs:35`
  `undocumented_unsafe_blocks`。
- `cargo check -p prism_world_runtime --offline --all-targets`：通过——新增的公开变体与字段没有破坏下游 crate。
- `cargo doc -p prism_world --no-deps --features scene_host`（`RUSTDOCFLAGS=-D warnings`）：本切片新增的
  公开项链接全部可解析；仍失败的一处是**既有**断链 `src/streaming_tick.rs` 里
  ``[`Self::DEFAULT`]``（`StreamingFrameBudget` 无此关联项，HEAD 上即存在，非本切片新增；如实列出、未修）。
