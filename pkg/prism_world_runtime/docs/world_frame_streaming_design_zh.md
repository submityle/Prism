# 世界帧编排器的流式阶段适配器：借用绑定与代价模型

日期：2026-12-31。版本：`pkg/prism_world_runtime` v0.1.0（feature `world_frame`）。适用引擎：Prism（Rust workspace，edition 2024）。
状态：**SHIPPED**（`prism_world_runtime::world_frame_streaming`，14 条新测试全绿；`prism_world_frame` 零改动）。

`prism_world_frame` 定义了四个阶段 trait，其中 `WorldFrameStreaming` 故意没有内置适配器：`StreamingTickDriver` 在整个 tick 期间独占借用 `&mut World` 与 `&mut SceneTreeLedger`，句柄必须活在拥有者处。本页记录这条「洞」怎么补：借用怎么绑、一帧一次提交怎么保证、`pass_work` 的数字从哪来、失败怎么归因、与既有三套预算怎么不打架，以及哪些事本片**没有**做（§9）。

## 1. 边界：适配器借用，不拥有

`StreamingTickDriver<'world, 'state, P, I, T>` 的结构决定了三种实现方式里只有一种能过编译：

| 方案 | 结果 |
|---|---|
| 阶段内 `new` 驱动 | `WorldFrameStreaming::pass(&mut self, …)` 拿不到 `&mut World`，因为阶段不拥有它 |
| 阶段拥有 `World`+`Ledger`，再借给同结构体里的驱动 | 自引用类型；本 crate `#![forbid(unsafe_code)]`，被排除 |
| 阶段**借用**宿主持有的 `World`+`Ledger`，驱动活在整个阶段生命周期 | **采用** |

第三种之所以不能退化成「每次 pass 重建驱动」：`StreamingTickDriver` 的 `tick`、`demands`、`prefetch`、`pool`、`hlod` 都没有 export/import 接口，重建会让 tick 序号归零、饥饿晋升与预取命中窗口每帧重来——那既不是既有 `StreamingTickDriver` 的语义，也会破坏本片自己承诺的确定性。

与 `pkg/prism_world_runtime/src/session.rs` 的 `WorldSession` 同构：那里也是 `WorldSession` 借用 `world`/`ledger` 并持有 driver（`session.rs:1058`、`session.rs:1392`）。

宿主必须接受的推论：阶段存活期间别人不能再拿 `&mut World`。需要世界又需要在帧内跑逻辑的，走 tick 自己的阶段 ⑤ `StreamingPhysicsHook`，或者跨帧边界先 drop 阶段。

## 2. 结构与 API

`src/world_frame_streaming.rs`（871 行）：

```rust
pub type IoTickHook<I> = fn(&mut I, u64);

pub struct StreamingTickStage<'world, 'state, P, I, T, H = prism_world::NoopPhysicsHook>
where P: SceneEcsProvider, I: StreamingCellIo, T: NestedSceneProvider, H: StreamingPhysicsHook;

impl<…> StreamingTickStage<'_, '_, P, I, T, H> {
    pub fn new(host: SceneEcsHost<'world, P>, ledger: &'state mut SceneTreeLedger,
               trees: T, io: I, config: StreamingTickConfig, hook: H) -> Self
        where P::Error: core::fmt::Debug;
    pub fn from_driver(driver: StreamingTickDriver<'world, 'state, P, I, T>, hook: H) -> Self;

    pub fn with_candidates(self, Vec<SceneTreeKey>) -> Self;   pub fn set_candidates(&mut self, Vec<SceneTreeKey>);
    pub fn with_limits(self, NestedSpawnLimits) -> Self;       pub fn set_limits(&mut self, NestedSpawnLimits);
    pub fn with_policy(self, StreamingStagePolicy) -> Self;    pub fn set_policy(&mut self, StreamingStagePolicy);
    pub fn with_tick_hook(self, IoTickHook<I>) -> Self;        pub fn clear_tick_hook(&mut self);

    pub const fn policy(&self) -> StreamingStagePolicy;
    pub const fn driver(&self) -> &StreamingTickDriver<'world, 'state, P, I, T>;
    pub const fn driver_mut(&mut self) -> &mut StreamingTickDriver<'world, 'state, P, I, T>;
    pub const fn hook(&self) -> &H;                            pub const fn hook_mut(&mut self) -> &mut H;
    pub const fn ticks(&self) -> u64;                          pub const fn interim_passes(&self) -> u64;
    pub const fn tick_hook(&self) -> Option<IoTickHook<I>>;
    pub fn into_driver(self) -> StreamingTickDriver<'world, 'state, P, I, T>;
}

impl<'world, 'state, P, I, T, H> prism_world_frame::WorldFrameStreaming for StreamingTickStage<'_, '_, P, I, T, H> {
    type Error = StreamingStageError;
    type Demand = [SectorId];
}

pub enum InterimPassPolicy { Defer, Reject }                    // Default = Defer
pub struct StreamingStagePolicy { pub enabled: bool, pub interim: InterimPassPolicy, pub payload_cap_bytes: u64 }
pub const DEFAULT_CELL_PAYLOAD_CAP_BYTES: u64 = 16 * 1024 * 1024;

pub enum StreamingStageCause { Demand, IoAdmission, Completion, Commit, Physics,
                               DuplicateFinalPass, Disabled, InterimRejected }
pub struct StreamingStageError { /* cause, phase, published, detail */ }
impl prism_world_frame::WorldFrameStageError for StreamingStageError { … }

pub fn streaming_pass_work(&StreamingTickConfig, &StreamingStagePolicy, WorldFramePassKind, bool) -> u64;
pub fn streaming_frame_reservation(&StreamingTickConfig) -> u64;
pub const fn tick_caps_are_unbounded(&StreamingTickBudget) -> bool;
```

`new` 收 `SceneEcsHost` 而不是 `&mut World`：宿主必须先 `SceneHost::load_cell` 让 cell 驻留，再交出去——tick 只刷新已驻留 cell。`from_driver` 给需要 HLOD 输入、持久化日志、或驱动跨帧复用（`WorldSession`）的宿主用。

## 3. 一帧至多一次提交

`StreamingTickPhase::ORDER` 是 `[Demand, IoAdmission, Completion, Commit, Physics]`，阶段 ④ 是唯一提交点（`reload_cells_and_trees_atomic`）。两侧都守住：

- **只跑一次 tick**。`Final` 通道调用 `driver.tick(…)`，其余通道不跑（见下）。同一 `pass.frame` 的第二次 `Final` 在被 tick 看到之前就被拒（`StreamingStageCause::DuplicateFinalPass`），所以错误编排的帧物理上不可能提交两次；拒绝时带上第一次的 `published()`，编排器据此得到 `PublishedRetained` 而不是回滚。
- **中间通道显式不提交**。`InterimPassPolicy::Defer`（默认）下中间通道不跑任何阶段，回执 `commit_attempted == false`、`phases` 为空、`deferred = 1`、`work_units = 0`——这恰好落在 `WorldFrameContractRule::InterimCommit` 与 `CommitPhaseMissing` 的合法侧，`FrameRunner::record_pass` 的契约检查天然通过。`InterimPassPolicy::Reject` 时 `supports_interim() == false`，`WorldFrameDriver::try_with_streaming_stride` 在建帧时就报 `WorldFrameConfigRule::StrideRequiresInterimStreaming { stride }`（fail-closed，不静默降级）。

`Defer` 的诚实语义：stride > 0 的中间通道**不采样 IO**，只在最终边界跑一次 tick。这对流式提交是正确的（一帧一提交），但它意味着 `stride` 对流式侧不产生「更早发起读」的收益——想那样做得让 tick 拆出不提交的 ①–③，而 `StreamingTickDriver` 目前没有这条公开路径（§9）。

## 4. work 代价模型

`pass_work` 不允许是常数。设 `B` = `driver.config().budget`（`StreamingTickBudget`），`F` = `config.frame`（`StreamingFrameBudget`），`cap = ceil(payload_cap / DECODE_BYTES_PER_UNIT)`，其中 `payload_cap` = `policy.payload_cap_bytes`（默认 16 MiB）、`DECODE_BYTES_PER_UNIT = 64 KiB`：

```text
io      = min(B.max_io_submissions, F.max_io_units)
cells   = min(B.max_cell_commits,   F.max_cell_commits)
trees   = min(B.max_tree_commits,   F.max_tree_units)
bytes_u = min(ceil(F.max_decode_bytes / 64 KiB), cells * ceil(payload_cap / 64 KiB))
physics = min(cells + trees, F.max_physics_touches)      // 每提交单位一次接触
declared = min(F.max_work_units, io + bytes_u + cells + trees + physics)
```

依据：`B` 的六个上限是 tick 在花任何东西之前就检查的 per-tick 提交/受理上限（`streaming_tick.rs:2250`、`:3047`、`:3217`），`F` 的六个上限是 tick 自己 `FrameLedger` 的 per-tick 工作上限（`FrameLedger::new` 在 `tick_with_hlod` 顶部重置），64 KiB 是 tick 自己的 `DECODE_BYTES_PER_UNIT`。`payload_cap` 补的正是「字节上限说明不了字节怎么分到 cell」这一个缺口，所以必须 ≥ IO provider 单 cell 最大载荷。

实际花销**只从 tick 读回**，不重算：`receipt.work_units = stats.frame.used.total_weight()`。中间通道声明并花费 `0`。

验算（`text/unit/world_frame_streaming.rs::declared_work_is_derived_from_the_tick_ledgers`）：

| 场景 | 期望 | 由来 |
|---|---|---|
| `B(8,4,4)` + `F::UNBOUNDED` | 1048 | `8 + 1024 + 4 + 4 + 8`（`bytes_u = 4 × 256`） |
| 上表 + `F(64, 3, 128 KiB, 2, 1, 6)` | 11 | `3 + 2 + 2 + 1 + 3` |
| 同上但 `F.max_work_units = 4` | 4 | 外层总上限 |
| 中间通道 / 未启用 | 0 | 不跑阶段 |
| `payload_cap = 0` | 24 | `8 + 0 + 4 + 4 + 8` |

## 5. 预算：三套账，各司其职，禁止双记账

| 预算对象 | 管什么 | 本适配器的动作 |
|---|---|---|
| `StreamingFrameBudget`（tick 内） | 一次 tick 内**哪一维**多少单位被受理 | 只读它的上限算 `declared`；从不写它的 `FrameLedger` |
| `StreamingShareLedger`（IO 适配层） | 提交前**按车道**的字节份额 | 不碰；重置只在宿主装的 `IoTickHook` 里调 `begin_tick` |
| `WorldFrameWorkLedger` 的 `Streaming` 维 | 整帧的**预留** | 只 `charge(declared)` 一次/通道；回执把 tick 自己的总数交回 |

三者量纲不同、位置不同（受理 / 准入 / 预留），没有重叠记账：`pass_work` 是两套上限的**投影**（不是第二本账），tick 的 `used` 是唯一事实，编排器的 `used` 只被 `charge` 一次。宿主必须让 `WorldFrameBudget::streaming_work ≥ declared`，否则 `FrameRunner::charge` 在 tick 碰 IO 之前就报 `WorldFrameCause::Budget { stage: Stream }`（有测试钉住 `ticks() == 0`）。

`StreamingShareLedger` 的 per-tick 计量只由 `StreamingCellIoAdapter::begin_tick` 重置，而阶段只看到 `I: StreamingCellIo`、不知道 provider 是否带账本。`IoTickHook`（`fn(&mut I, u64)`，函数指针，零分配）就是这个缝：宿主传 `StreamingCellIoAdapter::begin_tick`，重置每 tick 一次、且只在一处；不带账本的 provider 不装 hook 即可（`begin_tick` 是 no-op）。

## 6. 失败模型：稳定 code、可归因、不重复发布

`StreamingStageCause::code()` 是回执里的 `WorldFrameCause::Stage { code }`，与 `prism_world_frame` 既定风格一致：

| cause | code | 触发 |
|---|---|---|
| `Demand` | `streaming_demand_failed` | tick 阶段 ① 失败 |
| `IoAdmission` | `streaming_io_admission_failed` | 阶段 ② |
| `Completion` | `streaming_completion_failed` | 阶段 ③ |
| `Commit` | `streaming_commit_failed` | 阶段 ④（唯一提交点） |
| `Physics` | `streaming_physics_failed` | 阶段 ⑤ |
| `DuplicateFinalPass` | `streaming_duplicate_final_pass` | 同帧第二个 `Final`，tick 未跑 |
| `Disabled` | `streaming_disabled` | `policy.enabled == false` 却仍被调用 |
| `InterimRejected` | `streaming_interim_rejected` | `Reject` 策略下收到中间通道 |

「失败帧不发布、不重复提交」由两层保证：① 重复 `Final` 在 tick 之前拒绝，物理上不可能提交两次；② 阶段 ⑤ 失败发生在提交**之后**，`published()` 带上已发布的 cell/tree 数，`FrameRunner::resolve_failure` 因此给 `PublishedRetained`，绝不回滚已发布的树。

**契约注意（宿主必须知道）**：`FrameRunner::streaming_pass` 在 stage 返回 `Err` 时**不会**调 `record_pass`，所以失败帧的 `WorldFrameReport::streaming.commits == 0`，即使 tick 已经提交过。已发布量只在 `WorldFrameError::failure` / `rollback()` 上。宿主诊断请读 `error.rollback()`，不要读 `report.streaming`（该行为有测试注释钉住）。

另一条实测事实：tick 把 provider 提交失败（②）与 payload/完成 sector 不匹配（③）都转成 `StreamingDeferralCause::{Provider, PayloadMismatch}` 推迟，**不**失败整帧。所以适配器如实上报「帧成功、无提交、需求保留待下帧重试」，不伪造阶段失败（`a_refused_read_is_deferred_not_turned_into_a_frame_failure`）。

## 7. 确定性

同一输入两次跑逐字段相同：不引入时钟、熵源、哈希序或线程。测试 `two_identical_frame_sequences_report_identical_frames` 跑同一个三帧场景（stride 2，`advance(0)` / `advance(40 ms)` / `advance(80 ms)`）两次，逐帧比较整个 `WorldFrameReport`（`==`），第二帧起 tick 已带上一帧的 `demands`/`prefetch`/`tick` 状态。

## 8. 测试与实测输出

`text/unit/world_frame_streaming.rs`（982 行，14 条，按 `docs/CODE_RULES.md` §8.3 以 `#[path]` 挂载，`src/` 内无 `mod tests`）：

| 测试 | 钉住的不变量 |
|---|---|
| `declared_work_is_derived_from_the_tick_ledgers` | §4 公式逐项（5 组输入） |
| `a_frame_runs_one_tick_and_publishes_once` | 一帧 1 pass / 1 tick / 1 commit / `phases == ORDER` |
| `a_stride_defers_every_mid_frame_pass_without_committing` | stride 2、4 子步 → 2 pass（1 中间 1 最终）、1 tick |
| `a_deferred_pass_reports_no_phase_and_no_work` | 中间回执空 phases、`deferred = 1`、tick 序号不变 |
| `a_second_final_pass_for_the_same_frame_is_refused` | 稳定 code + `published()` 保留 + tick 不再跑 |
| `a_refused_read_is_deferred_not_turned_into_a_frame_failure` | 阶段 ② 失败是推迟不是失败 |
| `every_cause_has_a_stable_code` | 8 个 code、`phase()` 映射、`Display` |
| `a_failing_physics_hook_keeps_the_publish` | `PublishedRetained{cells:1}`、summary 不进账（§6 契约） |
| `a_frame_that_cannot_pay_the_declared_work_is_refused` | `WorldFrameCause::Budget` + `ticks() == 0` |
| `two_identical_frame_sequences_report_identical_frames` | §7 |
| `the_reject_policy_makes_a_stride_a_configuration_error` | `StrideRequiresInterimStreaming` |
| `the_tick_hook_runs_once_per_final_pass` | 每 tick 一次、带 1 基序号、中间通道不触发 |
| `a_disabled_stage_takes_no_part` | passes 0、`Streaming` 维花费 0 |
| `nested_limits_are_configurable` | `with_candidates`/`with_limits`/`Debug`/`into_driver` |

实测（`export CARGO_TARGET_DIR=/private/tmp/prism-t-frameadapter CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`）：

```text
cargo test -p prism_world_runtime --features world_frame --offline   → ok. 265 passed; 0 failed
cargo test -p prism_world_runtime --offline                          → ok. 224 passed; 0 failed（旧基线不退）
cargo fmt -p prism_world_runtime -- --check                          → 干净
cargo clippy -p prism_world_runtime --features world_frame --offline  → 本 crate 仅 1 条既有告警
                                                                      （lib.rs:1521 submit_stream_request 8 参，
                                                                        未加本 feature 时同样存在）
```

`pkg/prism_world_frame` 零改动（`git status` 无输出）。

## 9. 八维质量评估（`docs/CODE_RULES.md` §12）

| 维度 | 现状 | 依据 |
|---|---|---|
| 性能 | 满足 | 每帧最多一次 tick；中间通道零阶段、零 IO、零分配（仅 `StreamingPassReceipt::empty()` 一个空 `Vec`）；`IoTickHook` 是函数指针，无装箱、无 `dyn`；`pass_work` 是纯算术，无迭代、无分配 |
| 效果 | 满足 | 一帧一提交由结构保证（重复 `Final` 提前拒绝）；回执 phases 恒为 `ORDER` 前缀，契约检查通过；`published` 与 tick 的 `stats.committed` 同源 |
| 易用性 | 部分 | `new` 六参 + builder（`with_candidates`/`with_limits`/`with_policy`/`with_tick_hook`）；`StreamingStagePolicy::DEFAULT` 开箱可用；但宿主仍须自己先 `load_cell`、自己保证 `WorldFrameBudget::streaming_work ≥ declared`，这两点只能靠文档（§1、§5） |
| 易维护性 | 满足 | 单一职责（只做借用绑定 + 代价投影 + 错误翻译）；`no_std`（只用 `alloc`）；模块文档写「为什么不是另外两种形状」；无散落耦合，`prism_world_frame` 一行未改 |
| 易拓展性 | 满足 | 新增 feature `world_frame`（默认关闭，叠加在 `streaming_tick` 之上），不动既有 feature 的语义；`H` 泛型默认 `NoopPhysicsHook`，宿主可换；`from_driver` 允许换成任何 `StreamingTickDriver` 来源（HLOD、持久化日志、`WorldSession`） |
| 易迭代性 | 满足 | 本页 + `docs/version/v0.1.0.md` 增量条目；feature 门控让未开启方零影响（默认基线 224 条不变） |
| 健壮性 | 部分 | 所有失败走 `Result` + 稳定 code，无静默吞错；两处 fail-closed（预算不足在 tick 前拒绝、`Reject` 策略在建帧时拒绝）；确定性有测试。**未覆盖**：阶段 ④ 提交失败没有端到端测试（见下）；`StreamingStageError.detail` 对 tick 失败用 `format!` 分配 |
| 安全 | 满足 | `#![forbid(unsafe_code)]`（crate 级，未改为 `[lints] workspace = true`）；生产代码零 `unwrap/expect/panic!/todo!/println!`；`IoTickHook` 是 `fn` 指针、无 `dyn`、不跨线程；无全局可变状态 |

### 9.1 关键取舍与理由

1. **借用而非拥有**：牺牲「阶段自己就能构造」的便利，换掉自引用与 `unsafe`。代价是 `&mut World` 在阶段存活期间被独占——这与 tick 本身的语义一致（它本来就要独占一 tick）。
2. **中间通道整段跳过而非「只跑 ①–③」**：`StreamingTickDriver` 没有「不提交」的公开路径，硬拆要么改别人的 crate（本片禁止），要么复制一份阶段实现（必然与 tick 漂移）。选择 defer，把「stride 对流式侧无收益」写进文档而不是假装有。
3. **`declared` 取两层上限的 min，而非只看 tick 上限**：只看 `B` 会在 `F` 更紧时高估，导致编排器预留过多、帧被误拒；取 min 才既上界又不过度保守。`payload_cap` 是唯一需要宿主配置的量，默认 16 MiB 覆盖常规 cell。
4. **`published()` 只由 `stats.committed` 推导**：不额外记账，避免与 tick 的提交统计出现第二真相。

### 9.2 已知未覆盖项（PLANNED）

- **阶段 ④ 提交失败的端到端用例**。要触发 `reload_cells_and_trees_atomic` 失败需要一个会失败的 `NestedSceneProvider`/ledger 组合；本片只覆盖到阶段 ⑤（物理 hook）与 ①–③ 的 code 表。补法：在 `text/unit/` 加一个 `Trees` 变体让 tree staging 报错，或直接构造 `SceneReloadError` 走 `StreamingTickFailure { phase: Commit }`。**PLANNED**。
- **stride 对流式侧无预热收益**（§3）。需要 `prism_world` 提供「只跑 ①–③、不提交」的入口，或让 tick 接受一个 `commit: bool`。属于上游 crate 的改动，本片不做。**PLANNED**。
- **`declared` 是上界而非精确值**：tick 的实际受理量取决于 demand 派生（观察者距离、车道、池容量），`pass_work` 只能给上限。若宿主需要更紧的预留，可按上一帧 `report.streaming.work_units` 自适应——但那会让 `pass_work` 依赖历史，破坏确定性，故不做。**PLANNED**。
- **`StreamingStageError.detail` 对 tick 失败用 `format!("{failure:?}")`**：便于诊断但会分配，且内容包含上游类型的 `Debug` 形状，不适合当作稳定的机器可读字段（稳定的是 `code()`）。若要做结构化原因，应改为枚举而非字符串。**PLANNED**。
