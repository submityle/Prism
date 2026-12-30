# prism_world_physics_bridge 子步提交屏障设计

- 版本：v0.2（提交屏障从「一帧一次」扩展为「帧 + 子步序号」；物理每子步一整步）
- 适用引擎：Prism（`edition 2024`，`no_std + alloc`，纯 CPU）
- 状态：**SHIPPED**（实现 + 专项测试；`cargo test -p prism_world_physics_bridge` 现
  11 个 test target 共 175 passed + 1 ignored + 1 doctest，其中 `sdf_ecs_systems` 16 项）
- 关联：`pkg/prism_world_physics_bridge/docs/prism_world_sdf_ecs_systems_design_zh.md`（本文件的
  前身：帧屏障）、`pkg/prism_world/docs/fixed_step_substep_contract_zh.md`（调度侧契约）
- 回链模块：`pkg/prism_world_physics_bridge/src/ecs/systems.rs`、
  `pkg/prism_world_physics_bridge/src/ecs/runtime.rs`、
  `pkg/prism_world_physics_bridge/text/unit/sdf_ecs_substeps.rs`

## 1. 缺口

v0.1 的 `SdfPhysicsCommitBarrier { frame, committed: Option<u64> }` 只认「帧」：`advance()` 让
`frame += 1`，`step` 要求 `committed == Some(frame)`。这套语义把「一帧」和「一次物理积分」划成等号。

固定步长调度一帧却可能跑 N 步（30 Hz 帧 = 2×60 Hz 步，长停顿被 cap 到 8 步）。此时只有两种坏结果：

- 一帧只调一次 `step` → 另外 N−1 步被**静默丢弃**，模拟时间与物理状态发散；
- 一帧调 N 次 `step` → 第 2 次起 `committed == Some(frame)` 仍然成立，**重复积分同一帧**，
  且没有任何计数器能发现。

所以屏障必须按**子步**记账，并且把「漏步」变成显式错误。

## 2. 账本模型

### 2.1 票证

```rust
SdfSubStepId(u64)          // 0 = NONE，其余为 1 起的单调序号
SdfSubStepTicket {
    frame: u64,            // 该子步属于哪一帧
    substep: u32,          // 帧内零基下标
    steps_in_frame: u32,   // 该帧计划步数
    step_id: SdfSubStepId, // 全局单调序号
    dt_nanos: u64,         // 该子步的积分间隔
}
```

`SdfSubStepTicket::from_scheduler_step(frame, substep, steps_in_frame, step_id, dt_nanos)` 是宿主胶水：
调度侧的 `StepIndex::step_id()` 定义为 `absolute + 1`（1 起），与屏障的 1 起序号天然同构，
所以跨 crate 不需要共享类型，只需要一个整数。

### 2.2 屏障状态机

| 状态 | 字段 | 含义 |
| --- | --- | --- |
| 未提交 | `committed == None`, `frame == 0` | 从未 commit，`step` 立即报错 |
| 已提交待步进 | `committed == Some(frame)`, `admitted == None` | 可以 `commit_step` |
| 有票未步进 | `admitted == Some(id)` | 必须先 `step`，否则下一个 `commit_step` 报错 |
| 帧已封 | `steps_executed + steps_abandoned == steps_planned` | 可以 commit 下一帧 |

`next_step_id` 只增不减（`abandon` 也不会回收）。因此「旧票再投一次」永远能被识别为
`StaleTicket`，而不是被误当成新帧的子步。

### 2.3 接口

| 方法 | 语义 | 失败 |
| --- | --- | --- |
| `commit_frame(steps)` | 开启新帧并发布计划步数 | 上一帧未封（`FrameNotSealed` / `PendingStepNotStepped`）、超屏障自身上限（`SubStepCapExceeded`） |
| `advance()` | 历史兼容：作废未封帧后按 1 步提交 | 不会失败（`u64`），损失记到 `steps_abandoned` |
| `commit_step(dt_nanos)` | 领取下一个子步票 | 未提交、有票未步进、计划步数已发完（`SubStepsExhausted`） |
| `step(ticket)` | 核销票证 | `StaleTicket` / `DuplicateStep` / `StepOutOfOrder` / `SubStepMismatch` |
| `finish_frame()` | 封帧并校验总数 | `MissingSubSteps { frame, planned, executed }` |
| `abandon_frame()` | 把未步进的计划步记成作废，返回作废数 | 不会失败 |

错误枚举 `SdfBarrierError` 带结构化字段并实现 `Display`/`std::error::Error`，便于宿主直接上报。

## 3. 驱动顺序

`sdf_physics_step_system` 把一帧拆成 N 次完整物理步，顺序与单帧 tick 完全一致：

```text
remove runtime, remove terrain, copy barrier
runtime.begin_frame(barrier.frame(), planned)
committed != Some(frame)                -> OrderingViolation，恢复资源后返回
check_budget(SubSteps, planned)         -> BudgetExceeded { kind: SubSteps }
for _ in 0..planned:
    ticket = barrier.commit_step(dt_nanos)?        // 发号
    ok     = runtime.step_substep(world, ticket, terrain)?  // 提取→预算→镜像→生成→求解
    if !ok { barrier.abandon_frame(); break }      // 物理内部失败：作废未跑步
    apply_writeback(world, runtime.writeback())    // 立即回写，下一步提取到的是新状态
    barrier.step(ticket)?                          // 核销
if !aborted { barrier.finish_frame()? }
insert barrier, restore(report, runtime, terrain)
```

两个关键点：

1. **回写发生在子步之间**。第 N 步提取到的就是第 N−1 步解出的位姿/速度，这与「N 帧各跑一步」
   的时序逐位相同——这是 `one_frame_of_two_substeps_equals_two_frames_of_one` 能逐位相等的原因。
2. **`sdf_physics_writeback_system` 变成幂等的空操作**。驱动已经内联回写并置
   `runtime.writeback_applied() == true`，所以既有 `Commit → Step → Writeback` 调度链不需要改结构，
   也不会二次写入。

## 4. 预算：第四项 `SubSteps`

`SdfPhysicsBudgetKind` 追加 `SubSteps`，`SdfPhysicsBudget` 追加 `max_substeps_per_frame: u32`
（`Default` = 8，`unlimited()` = `u32::MAX`，`new()` 增为 5 个参数——仓内无调用方，签名变更无兼容负担）。
四项都是 fail-closed：拒绝发生在**任何组件写入之前**，`applied == 0`、位姿逐位不变。

子步数、接触数、work 三项在一次子步内的检查顺序是：子步数（帧级，进入循环前）→ bodies →
contacts → work（每个子步各自检查，报告里累加为帧总量）。所以「每子步接触数 / 每子步 work」
仍是每子步上限，而不是帧总量上限。

## 5. 兼容性

- `sdf_physics_commit_system` 语义不变（= `advance()`，1 步）；既有 5 个单帧 ECS 用例原样通过，
  **没有修改任何既有测试**。
- 新增 `sdf_physics_commit_frame(world, steps)`：调度侧一帧 N 步用它一次提交 N；返回
  `Result<u64, SdfPhysicsCommitFrameError>`，失败时不改动世界（因为屏障先算后写）。
- `SdfPhysicsTickReport` 追加 `steps_planned/steps_executed/steps_abandoned/substep/first_step_id/
  last_step_id` 与 `covers_all_steps()`；`queries`/`work`/`support_evaluations` 语义由「一次 tick」
  改为「一帧内累加」，字段名不变。

## 6. 证据（`text/unit/sdf_ecs_substeps.rs`，8 项）

| 用例 | 断言 |
| --- | --- |
| `two_substep_frame_runs_physics_twice` | 计划 2 / 执行 2 / `first..last = 1..2` / `applied = 2` / 两步步长累加正好两倍 |
| `one_substep_frame_matches_the_single_step_system` | `commit_frame(1)` 与 `commit_system` 位姿逐位相同、`applied` 相同 |
| `one_frame_of_two_substeps_equals_two_frames_of_one` | 位姿逐位相同；`work`/`queries` 等于两次单帧之和；`last_step_id` 绝对值连续 |
| `duplicate_substep_is_refused_and_changes_nothing` | 同一帧第二次 step → `SubStepsExhausted`，`applied = 0`，组件逐位不变 |
| `skipped_and_missing_substeps_are_refused` | 跳号票 `StepOutOfOrder`、未步进票不能替换 `PendingStepNotStepped`、少跑一步 `MissingSubSteps` 且无法被下一帧覆盖、旧帧票 `StaleTicket` |
| `each_ceiling_rejects_before_any_write` | 子步数/接触数/work 各减一 → `BudgetExceeded`，`applied = 0`，位姿逐位不变 |
| `abandoned_substeps_are_counted_and_the_next_frame_commits` | 4 步跑 2 步后 `abandon_frame() == 2`、封帧成功、下一帧可提交、`next_step_id` 不回退 |
| `replaying_the_same_substep_sequence_is_bit_identical` | 3 帧 × 2 步两遍：报告逐字段、位姿逐位、写回表逐行相同 |

## 7. 数字

- `cargo test -p prism_world_physics_bridge --offline`：**175 passed + 1 ignored + 1 doctest**
  （基线 167 + 1 ignored + 1 doctest；`sdf_ecs_systems` 8 → 16）。
- `cargo test -p prism_world --features scene_host --offline`：lib **80** + scene_transaction 21 +
  streaming_tick 38 = **139**（基线 129，调度侧新增 10 项）。
- `cargo fmt -p prism_world_physics_bridge -p prism_world -- --check` 干净。
- `cargo clippy --all-targets`：本次改动文件 **0 告警**；crate 内既有告警 15 条（`lib.rs:61/351/466`、
  `sdf.rs:500/526`、`sdf/sphere_batch.rs:4/376`、`text/unit/sdf_contact_cache.rs:843/1000/1321`、
  `text/unit/sdf_sampling.rs:255`、`text/unit/sdf_terrain_contact.rs:1119/1267/1900`）原样保留，未修。

## 8. 边界与决策点

- **跨 crate 无共享类型**：`prism_world_physics_bridge` 不依赖 `prism_world`（反之亦然），两个
  `Cargo.toml` 都不在本轮写集内。因此屏障侧只提供 `from_scheduler_step(frame, substep, steps, step_id, dt)`
  这样的整数适配器，调度侧用同构的 mock 体（`LedgerBody`）证明契约。真正的宿主胶水在
  `prism_world_runtime` 里落地时，只需把 `StepIndex` 的四个字段透传进来。
- **作废与回退不对称**：调度侧 `abandon_unexecuted_steps` 会把 `step_index` 拨回，而屏障的
  `next_step_id` 永不回退。两者各自自洽（调度侧保证「步号 = 已跑步数」，屏障侧保证「票永不复用」），
  但宿主不能把两套编号当同一账本；文档化而非强行统一，因为统一需要共享 crate。
- **`inline_writeback` 使 `Writeback` 系统幂等**：宿主若在 Step 之后另行回写不会写两遍，但也就
  不能再从 `SdfPhysicsRuntime::writeback()` 读到「待写」表——读到的是已写表的快照。
- **朝向仍不积分**、**胶囊 ECS 端到端用例仍缺**：与既有边界一致，本轮未扩展。
- **`max_substeps_per_frame` 有两个来源**：屏障自身的 `with_substep_cap`（宿主显式设置）与
  预算 `max_substeps_per_frame`（fail-closed）。两者独立，取更严者生效；测试覆盖的是预算那一条。
