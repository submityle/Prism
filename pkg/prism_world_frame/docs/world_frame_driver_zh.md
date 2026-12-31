# prism_world_frame 世界帧编排器

`prism_world_frame` 是「世界系统」的最后胶水层：它不重新实现任何子系统，只把
固定步长时钟、SDF 物理子步、世界模拟、流式提交、驻留/HLOD 选择按**一个真实帧**
串起来，并把「谁先谁后、掉帧时丢谁、失败时保留什么」变成可断言、可复现、可引用的
契约。编排器只做编排与记账，物理/流式/模拟的内部算法一律调用既有 API —— 它能编译
通过本身就证明既有 API 够用。

## 1. 帧内固定次序

`WorldFrameStage::ORDER` 是帧的八个位置，顺序固定，报告里的
`WorldFrameReport::stage_order` 逐位置记录本次帧实际走过的阶段：

| # | 阶段 | 谁在做事 | 出处（既有契约） |
|---|------|----------|------------------|
| 0 | `Clock` | `FixedStepClock::advance` 接纳时间戳、切出 N 个子步 | `pkg/prism_world/src/fixed_step.rs`（`advance`）、`pkg/prism_world/docs/fixed_step_clock_zh.md` |
| 1 | `Prepare` | 打开物理账本、申请帧级子步预算 | `SubStepScheduler::advance` 先 `body.begin_frame(plan)`；`pkg/prism_world/docs/fixed_step_substep_contract_zh.md` §2 |
| 2 | `Physics` | 每个子步消费一张票证并步进 | `fixed_step.rs`（`SubStepBody::physics_step` 先于 `simulation_step`）；`pkg/prism_world_physics_bridge/docs/prism_world_sdf_substep_barrier_design_zh.md` §3 |
| 3 | `Simulate` | 世界模拟 tick | `pkg/prism_world_sim/src/sim.rs`（`WorldSim::step`）；同上 §3 |
| 4 | `Region` | 本帧侵蚀 delta 写回 → 砖块/接缝/碰撞/导航重建（feature `region`，见 §8） | `pkg/prism_world_terrain/src/region_rebuild.rs`（`rebuild_regions`、"the order is a contract"）、`pkg/prism_world_terrain/src/heightfield_edit.rs`（`prepare`/`apply`）、`pkg/prism_world_runtime/src/carve_bridge.rs`（侵蚀 → `HeightEditInvalidation`） |
| 5 | `Stream` | 流式五阶段（提交只允许一次） | `pkg/prism_world/src/streaming_tick.rs`（`StreamingTickPhase::ORDER`）；`pkg/prism_world/docs/streaming_tick_design_zh.md` §3、§4 |
| 6 | `Residency` | HLOD 选择与请求生成 | `pkg/prism_world_residency/src/hlod_streaming.rs`（`HlodStreamingSelector::plan`）；`pkg/prism_world_residency/docs/hlod_streaming_zh.md` |
| 7 | `Seal` | 封帧、核对账本算术 | `fixed_step.rs`（`FrameSeal::from_report`，`end_frame` 在成功与中止两条路径各调用一次） |

### 1.1 每条次序约束为什么是这个顺序

1. **物理先于模拟，且每个子步内如此。** `SubStepScheduler::advance` 在一个子步里
   先 `physics_step` 再 `simulation_step`，因此物理永远不会观察到同一步的模拟结果
   （`fixed_step.rs` 该函数上的注释）。编排器把这个内外顺序原样保住：`Physics(k)`
   一定在 `Simulate(k)` 之前，`text/unit/frame_order.rs`
   `three_substeps_run_physics_before_simulation_each` 用 10 条调用序列断言它。
2. **物理账本必须先 commit 再 step。** `SdfPhysicsCommitBarrier::commit_frame`
   打开一帧，`commit_step` 才发票证，`step` 才消费票证；未 commit 就发票证是
   `SdfBarrierError::NotCommitted`（`systems.rs`，设计文档 §2.2 状态机表）。所以
   `Prepare` 里先 `commit_frame(plan.steps)`，`Physics` 才逐子步 `commit_step`。
3. **子步编号不对称，编排器不试图对齐两边。** 调度器中止时会回退「未执行」的编号，
   而屏障的 `next_step_id` 只增不回退（`fixed_step_substep_contract_zh.md` §8）。
   编排器因此把票证当作独立账本：报告里 `physics.first_ticket`/`last_ticket`
   逐帧单调递增，`text/unit/physics_adapter.rs`
   `a_budget_refusal_mid_frame_abandons_the_rest_and_the_next_frame_recovers`
   断言被作废的那一帧没有回收票证编号（下一帧 `first_ticket == 3`）。
4. **流式提交只允许一次，而且必须是本帧最后一次流式动作。** 流式 tick 的第 ④ 阶段
   是单点原子提交 `reload_cells_and_trees_atomic`，第 ⑤ 阶段在提交之后运行且不可
   回滚（`streaming_tick.rs`；设计文档 §4「失败原子性」）。编排器把这条约束夹成两条
   硬规则：`Interim` 通道（帧中，`streaming_stride > 0` 时的中间通道）**禁止**提交，
   违反即 `WorldFrameContractRule::InterimCommit`；同一帧出现的第二次提交即
   `SecondCommit`。`text/unit/frame_failure.rs` 与
   `text/unit/frame_order.rs` 各有一条断言。
5. **地形写回在模拟之后、提交之前。** 写回的输入是**本帧**仿真输出（放在 `Simulate`
   之前就只能看到上一帧的 delta），产物是**流式提交要发布的几何**（放在 `Stream` 之后，
   接缝就会用改前顶点焊、砖块/网格世代对不上，正是 `region_rebuild` 的
   `StaleMesh`/`StaleBricks`/`StaleSeamRow` 检查）。触发点是最后一个子步的末尾，
   一帧一次；`steps_planned == 0` 的帧不进入。详见 §8 与
   `pkg/prism_world_frame/docs/region_stage_design_zh.md`。
6. **驻留选择在提交之后，且失败不留痕。** `HlodStreamingSelector::plan` 的派生阶段
   在任何状态改动之前就可失败，被拒的一遍不会改写驻留状态
   （`hlod_streaming.rs`；`hlod_streaming_zh.md`「可断言与确定性」）。编排器把它放在
   `Stream` 之后，正好是「这一帧能看到新提交的资产」的第一步。
7. **封帧只看算术，不看情绪。** `FrameSeal` 由调度器在成功与被中止两条路径各产生一次
   （`fixed_step.rs` `abort` 路径同样调用 `end_frame`），编排器在 `Seal` 里核对
   `steps_executed + steps_abandoned == steps_planned`，不等即
   `WorldFrameContractRule::SealArithmetic`。

## 2. 预算：一维一维在动作前检查，差一即拒

`WorldFrameBudget` 有六个维度，与 `WorldFrameWorkDimension::ORDER` 一一对应：
子步数、模拟 work、物理 work、地形写回 work、流式 work、驻留 work。每一维都在**动作之前**走
`WorldFrameWorkLedger::reserve`：`required = used + requested`，`required > limit`
即 `WorldFrameBudgetExceeded`（带 `used/requested/required/limit` 与 `overshoot()`），
此时该动作一次都没发生。`text/unit/frame_budget.rs` 用八条测试逐维「减一即拒」：

| 维度 | 拒绝阶段 | 断言 |
|------|----------|------|
| 子步 | `Prepare` | 已用 0、请求 3、上限 2，物理一次都没跑 |
| 物理 | `Physics` | 上限 0，`physics.steps == 0` |
| 模拟 | `Simulate` | 物理已跑 1 步、模拟 0 步 |
| 地形写回 | `Region` | 编辑未 apply、几何指纹不变（`text/unit/region_stage.rs::budget_refusal_precedes_the_first_change`） |
| 流式 | `Stream` | 提交未发生 |
| 驻留 | `Residency` | 已发生的提交保留，`residency.is_none()` |

地形写回维默认**关闭（上限 0）**：`WorldFrameBudget::new(..)` 沿用它原来的五个参数，
宿主装了地形阶段却忘了给预算，第一帧有 delta 时会在第一次写盘前得到
`WorldFrameCause::Budget { stage: Region, .. }`，而不是无预算地跑（fail-closed）。
需要时用 `WorldFrameBudget::with_region_work(limit)` 显式打开。

预算之外还有一层**超额**检查：阶段为自己的动作申报 `x`，实际却记账 `y > x`，
即 `WorldFrameCause::Overspend { stage, dimension, declared, actual }`
（`a_stage_that_spends_more_than_it_declared_is_rejected`）。申报值是上限而不是
估计值 —— 模拟适配器申报的是整个 tick 的 work 上限（`TickBudget::work_units`），
所以预算永远不会被 tick 的内部算法吓到。

## 3. 失败策略：显式、可测、不留白

`WorldFrameError { failure, report }` 不是一个字符串，而是一份结构化判定：
`WorldFrameFailure { stage, cause, rollback, recovery }`，并附带**已经发生**的那部分
`WorldFrameReport`（掉帧/中止的帧也要可观测）。

### 3.1 `stage` —— 在哪一位置停的

`stage` 是 `WorldFrameStage`。时钟拒绝（时间戳回退等）落在 `Clock`，并且此时
`stage_order == [Clock]`；`begin_frame` 失败按调度器的约定落在 `Prepare`。

### 3.2 `cause` —— 三类原因，互不吞并

- `Clock(FixedStepError)`：时钟自己的判据，原样透出（`NonMonotonic` 等）。
- `Stage { stage, code }`：子系统拒绝，`code` 是子系统自己的稳定码
  （例如适配器的 `"simulation_failed"`、`"physics_step_failed"`、
  `"residency_rejected"`，或屏障的 `"not_committed"`），不是编排器的 `"stage_failed"`。
- `Budget { stage, exceeded }` / `Overspend { .. }`：本 crate 的预算判定。
- `Contract { stage, rule }`：子系统回报的回执与帧的契约不一致
  （`InterimCommit`、`SecondCommit`、`PhaseOrder`、`CommitPhaseMissing`、
  `SubStepCount`、`FrameNumber`、`SealArithmetic`）。

### 3.3 `rollback` —— 本帧已做的动作保留什么

| `WorldFrameRollback` | 含义 |
|----------------------|------|
| `NothingPublished` | 没有任何可观测动作落地 |
| `SubStepsRetracted { executed, retracted }` | 子步层面可回退：`retracted` 个未执行的子步被作废 |
| `PublishedRetained { cells, trees }` | 已经提交的世界状态无法回滚，如实记账 |

提交之后没有回滚路径（`streaming_tick.rs` 第 ④ 阶段是单点原子提交、第 ⑤ 阶段不可
回滚），所以一旦发生提交，`rollback` 必然是 `PublishedRetained`；而驻留计划失败
（发生在尾巴上、最后一个子步还没被计入 `steps_executed`）会落到
`SubStepsRetracted { executed: 0, retracted: 1 }` —— `text/unit/residency_adapter.rs`
把这条不对称显式断言下来。

### 3.4 `recovery` —— 下一帧怎么回来

`LaterTimestamp`（时钟拒绝，换一个更大的时间戳）、`NextFrame`（普通失败，下一帧
继续）、`NextFrameAfterPhysicsAbandon`（封帧算术失败，物理已自行 abandon）、
`HostRepair { stage }`（契约被破坏，宿主必须修配置/装配，不是重试能解决的）。
判定顺序是「契约优先于时钟，时钟优先于其它」：契约错误重试必然复现，先修装配。

### 3.5 恢复是实测的，不是承诺

`text/unit/frame_failure.rs`（10 项）逐条覆盖：模拟在 3 步的第 2 步失败 →
`SubStepsRetracted { executed: 1, retracted: 2 }` + `NextFrame`，清除故障后下一帧
照常；物理 `begin_frame` 失败 → `Prepare` + `SubStepsRetracted { 0, 3 }`；流式在最后
一遍失败 → 最后一步未被计入；驻留失败于提交之后 → `PublishedRetained { cells: 12,
trees: 4 }`；`frame_override` / `planned_override` / `seal_executed_override` 三种回执
造假分别触发 `FrameNumber` / `SubStepCount` / `SealArithmetic`；时钟回退触发
`NonMonotonic` 且后续合法时间戳恢复正常。适配器侧同样实测：物理预算在第三步被拒后
屏障作废剩余子步并封帧，下一帧一张新票证即可恢复（`physics_adapter.rs`）。

## 4. 确定性

- 时间只从 `advance(now_nanos)` 传入，内部不读时钟、不取随机数。
- 所有容器是 `Vec` 且按固定次序写入；流式/驻留子系统本身已用 `BTreeMap` 与排序键
  （`streaming_tick_design_zh.md` §6、§11.7）。
- 报告逐字段可比较（`WorldFrameReport: Eq`），`alpha` 是 Q16.16 定点。
- 证据：`text/unit/frame_determinism.rs` 两遍跑同一时间戳序列
  `[STEP, 4×STEP, 5×STEP, 5×STEP, 6×STEP, 20×STEP, 22×STEP]`，逐帧
  `assert_eq!` 比较成功帧的 `WorldFrameReport` 与失败帧的 `WorldFrameFailure`，
  并比较四类阶段的完整调用日志；掉帧帧也各跑两遍逐字段相同。

## 5. 与既有 API 的分工（本 crate 不重复实现什么）

| 既有 API | 本 crate 的角色 |
|----------|-----------------|
| `FixedStepClock` / `SubStepScheduler` / `FramePlan` / `FrameSeal` | 直接持有与调用，不新写时钟；`runs_streaming` 的 stride 语义原样复用（按 `SubStepScheduler` 的 `Copy` 快照算通道数，不复制判定逻辑） |
| `SdfPhysicsCommitBarrier` | 适配器只翻译 `FramePlan`/`StepIndex`/`FrameSeal`，票证与状态机全归屏障 |
| `WorldSim::step` / `TickBudget` | 适配器只挑预算并读回执 |
| `StreamingTickDriver` | 归宿主所有（它借用 `&World` 与 `&mut SceneTreeLedger`），本 crate 通过 `WorldFrameStreaming` 收下一份**回执**并负责「提交只许一次」的判定 |
| `HlodStreamingSelector` | 适配器持有 selector + state + 有序簇表，只调用 `plan` |
| `prism_world_runtime` 的 feature 收口范式 | 三个重依赖全部 optional + feature 收口（见 `Cargo.toml` 注释） |

流式阶段为什么不做成内置适配器：`StreamingTickDriver` 在一次 tick 期间同时借用
`&World` 和 `&mut SceneTreeLedger`，句柄必须活在拥有这两个值的地方；把驱动搬进
crate 会把世界所有权也搬进来。因此本 crate 只定义 `WorldFrameStreaming`，
宿主在 `tick()` 之后把 `StreamingTickReport` 翻译成 `StreamingPassReceipt`。

## 6. 最小 feature

`default = ["simulation"]`；`physics` / `residency` / `region` / `all` 可选。核心编排器在零
子系统下也能编译并跑固定步长帧（`&()` 实现的空阶段），
`text/unit/frame_order.rs::the_empty_driver_still_runs_a_fixed_step_frame` 与
`cargo check -p prism_world_frame --no-default-features` 同时证明这一点。
`region` 默认**关闭**：关掉时 `WorldFrameTerrainWriteback` 与 `prism_world_terrain`
都不参与编译，帧行为与扩容前逐位相同（`Reg = ()`）。

## 7. 边界与决策点

1. **一次 tick 一次提交**：因为第 ④ 阶段是单点原子提交，本帧最多一次流式提交；
   `streaming_stride > 0` 只允许开出**不提交**的中间通道，
   `try_with_streaming_stride` 在装配期就拒绝「需要中间通道但阶段只会提交」的组合
   （`WorldFrameConfigRule::StrideRequiresInterimStreaming`）。
2. **子步编号两侧不对称**是既有设计（设计文档 §8），本 crate 不尝试对齐，只在报告里
   分别暴露 `first_step`（调度器侧）与 `first_ticket`/`last_ticket`（屏障侧）。
3. **物理 work 是平摊值**：屏障数的是子步而不是工作量，适配器按 `work_per_step`
   申报（默认 1）。真实代价模型应由宿主注入，而不是本 crate 猜。
4. **未做**：`SchedulerOwnedPhysics` 的 ⑤ 阶段钩子没有接进本 crate（流式阶段在
   本 crate 里是「一遍 = 一次调用」，⑤ 属于宿主侧的 tick 内部）；
   多世界/多视口的帧合并、异步提交的完成通知、GPU 侧时间线均不在本 crate 范围内。

## 8. 地形写回与重建阶段（`Region`，feature `region`）

位置、数据流、work 记账口径、失败分类与续跑语义都在
[`region_stage_design_zh.md`](./region_stage_design_zh.md) 里，此处只记三条与本文档
直接相关的结论：

1. **位置是契约**：`Region` 在 `Simulate` 之后（输入是本帧仿真输出）、`Stream` 之前
   （提交发布的是改后几何）。`WorldFrameStage::position()` 与 `ORDER` 同步扩到 8 位，
   `text/unit/region_stage.rs::stage_order_places_region_between_simulate_and_stream`
   断言 `Simulate < Region < Stream` 且 `position()` 与 `ORDER` 一致。
2. **work 是读回来的，不是估的**：申报值 = 宿主映射申报 + `HeightEditPlan::stats().work_units`
   + `RebuildPlan::work_units()`；上报值用 `RegionRebuildReport::work_units()` 实测，
   差额走既有的 `Overspend` 检查。预算拒绝发生在 `store.apply` **之前**。
3. **侵蚀映射走端口**：本 crate 不能依赖 `prism_world_runtime`（它已可选依赖本 crate，
   反向即 `error: cyclic package dependency`），所以映射由宿主实现
   `WorldFrameErosionSource`，帧侧只认 `HeightEditPlan`；测试用 terrain 原生
   `HeightfieldEditStore::prepare` 造真 delta，不复制映射逻辑。
