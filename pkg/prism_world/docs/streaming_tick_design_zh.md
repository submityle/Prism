# prism_world 确定性世界流式 tick 驱动设计

- 版本：v0.1
- 适用引擎：Prism（脱离 Bevy 后的独立引擎，`edition 2024`，`no_std + alloc`，纯 CPU、无 GPU、无 runtime 依赖）
- 状态：**SHIPPED**（实现 + 13 项专项测试 + 既有回归通过；见 §7 验证）。
  `prism_world_runtime::io_preempt::PreemptiveCellIo` 作为 `StreamingCellIo` 的适配为 **PLANNED**（见 §8.1）。
- 关联：`pkg/prism_world/docs/scene_unified_reload_transaction_zh.md`、`docs/prism_world_system_implementation_zh.md` M1–M3
- 回链模块：`pkg/prism_world/src/streaming_tick.rs`、`pkg/prism_world/text/unit/streaming_tick.rs`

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
| `StreamingCellIo` | 驱动唯一依赖的 IO 抽象：`submit(&mut self, SectorId) -> Result<u64, Self::Error>`（返回请求令牌）、`poll(&mut self, token) -> Option<Result<StreamingCellPayload, Self::Error>>`（`None` = 未就绪）、`cancel(&mut self, token) -> bool` |
| `StreamingCellPayload { sector, bytes }` | 一次读取的完成结果，自带 sector 身份，用于识别错配 |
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
`max_io_submissions` 个，逐个 `io.submit(sector)`。成功则记 `token`、状态转 `InFlight`、记入 `stats.submitted`；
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
- `Ok(payload)` 且 `payload.sector == sector` → 存入 `payload`，状态转 `Ready`，记入 `stats.completed`；
- `Ok(payload)` 但 sector 错配 → 视为失败（`defer_pending(Completion)`，令牌清空、`payload` 丢弃）；
- `Err(e)` → `defer_pending(Completion)`，原因 `format!("{e:?}")`。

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

成功：`committed = Some(outcome)`，逐个把已提交 sector 移出队列，并把其 `payload` 折叠进
`payload_bytes`（累加）与 `payload_checksum`（FNV-1a），`persistence_snapshot` 取自 outcome。
失败：对**每个** `Ready` sector 调 `defer_ready(Commit)`（保持 `Ready`、保留 `payload`、`retry_at` 退避），
`commit_error = Some(e)`，`committed = None`，`commit_attempted = true`。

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
CARGO_TARGET_DIR=/private/tmp/prism-t-tick CARGO_PROFILE_DEV_DEBUG=0 \
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
cargo test -p prism_world --features scene_host --offline
```
- `--lib` 既有回归：**52 passed / 0 failed**；
- `--test scene_transaction`：**10 passed / 0 failed**；
- 新增 `--test streaming_tick`：**13 passed / 0 failed**（合计 75 passed / 0 failed）。

13 项测试：`tick_runs_the_five_phases_in_order`、`commit_waits_for_the_completion_phase`、
`demand_lanes_and_scores_follow_the_observer`、`io_admission_is_budgeted_and_keeps_a_stable_order`、
`commit_failure_defers_the_ready_cells_and_retries_next_tick`、`tree_failure_keeps_cells_and_old_trees_intact`、
`physics_failure_keeps_the_committed_cells`、`persistence_snapshot_is_committed_with_the_cells`、
`eviction_cancels_the_in_flight_read`、`mismatched_payload_is_deferred_then_retried`、
`submit_and_poll_failures_back_off_and_retry`、`sustained_pressure_serves_every_sector`、
`tick_sequence_is_deterministic`。

- `cargo fmt -p prism_world -- --check`：通过（本切片两个文件已 `rustfmt --edition 2024`）。
- `cargo clippy -p prism_world --features scene_host --all-targets --no-deps --offline -- -D warnings`：
  新增/改动文件**零告警**；仍失败的是**写集之外的既有告警**（如实列出、未修）：
  `src/scene_host.rs:1227` `collapsible_if`、`src/scene_host/regression_tests.rs:238-239`
  `field_reassign_with_default`、`src/scene_host/persistence_bridge.rs:543` `items_after_test_module`、
  `src/lib.rs:649` `unnecessary_qualification`、`src/lib.rs:715` `unnecessary_qualification`（后两项在 `lib.rs` 既有的
  内联 `mod tests` 里，非本切片新增）、`benches/world_tick.rs:35` `undocumented_unsafe_blocks`，
  以及依赖 `prism_ecs/src/reflect_bridge.rs:124` 的 `unnecessary_qualification`。

## 8. 已知边界与取舍

1. **`PreemptiveCellIo` 适配为 PLANNED**。本切片只定义 trait 并用确定性内存 provider 实现；
   在 `prism_world_runtime` 里写 `impl StreamingCellIo for PreemptiveCellIoAdapter`（方向 runtime → world）
   是下一步，本次写集不允许改 runtime，故未实施，也不宣称 runtime 链路已接。
2. **不解析载荷**。`StreamingCellPayload` 只有 `sector` + 字节；驱动不做 schema 解码、不做资源驻留判定，
   只做字节计数与 FNV-1a 指纹。解码/驻留属 provider 与 `prism_scene` 的职责。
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

**无破坏性变更，纯新增**。`reload_cells_and_trees_atomic` / `reload_pending_cells_and_trees_atomic` /
`SceneEcsHost` 的 staging 原语均未改动，驱动只调用。`lib.rs` 只加 `pub mod streaming_tick;` 与 16 项
`pub use streaming_tick::{…}`；`Cargo.toml` 只加一条 `[[test]] name = "streaming_tick"`。不新增外部依赖，
`Cargo.lock` 未变。驱动刻意**不**提供 `impl Drop`、不持有 `&mut World` 之外的别名，因此不影响既有借用结构。

## 10. 多维质量评估（§12）

| 维度 | 结论 | 依据 |
|---|---|---|
| 性能 | 满足 | 每 tick 一次 `BTreeMap` 遍历 + 三次排序 O(n log n)，n = 单 tick 需求数；无哈希、无锁、无 panic 路径、无 `unsafe`；热路径只有一次 `submit`/`poll` 调用与一次事务提交 |
| 效果 | 满足 | 五阶段顺序、四种失败点（IO 提交、完成、原子提交、物理钩子）各有用例；`entity_count` 强断言排除半提交；无饥饿有证明 + 实测最坏 6 tick |
| 易用性 | 部分 | `tick` 一个入口就够用，配置/统计都是纯数据；代价是调用方要提供 `StreamingCellIo` 实现并自己维护 tree 候选（§8.5） |
| 易维护性 | 满足 | 五阶段各一私有函数，阶段边界即失败边界；模块头把失败原子性、无饥饿、确定性三段论证写成注释；`no_std`、无 `unsafe` |
| 易拓展性 | 部分 | 加 lane、加预算维度、加轮询预算都是加字段；接 `PreemptiveCellIo` 只需一个适配器（§8.1）；真接物理世界也只需实现 `StreamingPhysicsHook` |
| 易迭代性 | 满足 | 纯新增 API + 独立 design 文档；trait 面只有三方法，runtime 侧适配可独立演进而不动本 crate |
| 健壮性 | 满足 | 所有失败都 `Result` + 记录 + 有界退避；不手工回滚（避免补偿逻辑自身出错）；`MaxRetryBackoff` 限住失败 sector 的配额占用 |
| 安全 | 满足 | `#![forbid(unsafe_code)]` 全域；无 FFI、无外部字节解析；`payload.sector` 错配被当作失败而不是信任，防止错配数据进入 cell staging |

取舍记录：本设计明确偏向**健壮性/确定性**（宁可每 tick 重排一次、宁可完成粒度粗一点，也要保证
「顺序可断言、失败零半提交、无饥饿可证明」），牺牲的是：完成回填的粒度（§8.3）、
驱逐语义的细腻度（§8.4）、以及 runtime 侧适配尚未落地（§8.1）。这三项都有明确后续路径，
均仍属 `PLANNED`；此外真实抢占式 IO 的吞吐/延迟、GPU 直传、cell schema 零拷贝解析、
物理世界的完整重同步也都不在本切片范围内。
