# prism_world 固定步长调度的「一帧 N 步」契约

- 版本：v0.2（帧级契约：`begin_frame` / `end_frame`、`step_id`、物理全覆盖断言）
- 适用引擎：Prism（`edition 2024`，`no_std + alloc`，纯 CPU、无浮点时钟）
- 状态：**SHIPPED**（实现 + 专项测试；`cargo test -p prism_world --features scene_host` 现
  lib 80 / scene_transaction 21 / streaming_tick 38 = 139 passed，doc-tests 0）
- 关联：`pkg/prism_world/docs/fixed_step_clock_zh.md`（时钟与三项预算）、
  `pkg/prism_world_physics_bridge/docs/prism_world_sdf_substep_barrier_design_zh.md`（物理侧账本）
- 回链模块：`pkg/prism_world/src/fixed_step.rs`、
  `pkg/prism_world/text/unit/fixed_step_substeps.rs`

## 1. 目标：一帧 N 步必须等于 N 帧各 1 步

时钟按真实经过时间决定一帧跑几步。物理必须**每一步都跑**，且「一帧 2 步」与「两帧各 1 步」
在状态上逐位相同——否则调度方式会污染物理结果，确定性断言就失去意义。

这条等价性由三件事共同保证：

1. 每步的 `dt_nanos` 恒为一个固定步长（`FixedStepClock::step_nanos`），不随帧间隔变化；
2. 物理回调每步调用一次，无降频（`physics_step` 是必选方法）；
3. 物理把回写落在子步之间，下一步提取到的是上一步解出的状态。

## 2. 新增帧级契约

`SubStepBody` 从「只有逐步回调」扩展为「帧前 + 逐步 + 帧后」三段，后两段带默认实现，既有实现不需改：

```rust
pub trait SubStepBody {
    type Error;

    fn begin_frame(&mut self, plan: FramePlan) -> Result<(), Self::Error> { Ok(()) }
    fn physics_step(&mut self, step: StepIndex) -> Result<(), Self::Error>;   // 必选
    fn simulation_step(&mut self, step: StepIndex) -> Result<(), Self::Error> { Ok(()) }
    fn streaming_pass(&mut self, pass: FramePass) -> Result<(), Self::Error> { Ok(()) }
    fn end_frame(&mut self, seal: FrameSeal) {}
}
```

`FramePlan` 是**帧前唯一的计划来源**：

| 字段 | 含义 |
| --- | --- |
| `frame` | 一基帧号 |
| `steps` | 本帧计划步数（`0` 是合法空闲帧） |
| `first_step` | 本帧第一步的绝对下标 |
| `dt_nanos` | 每步固定间隔 |
| `alpha` | 帧末插值分数 |
| `presentation_nanos` | 帧末渲染时基 |

`FramePlan::step_id_of(substep)` 给出该步的一基序号 = `first_step + substep + 1`，
与 `StepIndex::step_id()`（`absolute + 1`）完全一致。物理侧屏障的票号就用这个整数对接，
跨 crate 不需要共享类型。

`FrameSeal` 是**帧末唯一的执行结果**：`steps_planned`、`steps_executed`、`physics_steps`、
`steps_aborted`、`aborted`、`dropped_steps`，另有 `is_complete()`（跑满且未中止）。

`begin_frame` 失败时，调度器把该帧整体按中止处理：`steps_aborted = 0` 个回调失败但计划全部退回，
并在 `end_frame` 之前用 `aborted = true` 的 `FrameSeal` 封帧。因此宿主不会遇到「计划了却永远收不到
帧末信号」的悬空帧。

## 3. 三条失败路径

| 路径 | 触发 | 结果 |
| --- | --- | --- |
| 编译期漏步 | 实现 `SubStepBody` 却不写 `physics_step` | 编译失败（必选方法，无默认实现） |
| 运行期漏步 | 物理在某子步返回 `Err` | `SubStepOutcome::Aborted`，`clock.abandon_unexecuted_steps(remaining)` 退回未跑步，`drops.aborted += remaining` |
| 计划被拒 | `begin_frame` 返回 `Err` | 同上，`remaining = steps_planned`，本帧零步执行 |

`FrameStepReport::physics_covers_all_steps()` = `physics_steps == steps_executed &&
steps_executed == steps_planned`：既有的「物理步数 == 执行步数」断言加上「执行步数 == 计划步数」，
让「跑了一半就封帧」也不可能被当成成功。

## 4. 降频不回退物理

- `streaming_pass` 仍按 `streaming_stride` 降频，且**最后一步必跑一次**（`stride = 0` 时退化为每帧一次）；
- `physics_step` 与 `simulation_step` 不参与降频，`steps_executed` 次调用一次不少。

`streaming_stride_decimates_but_physics_covers_every_step` 用 stride 2 + 3 步断言：
`physics_steps == 3`、`streaming_passes == 2`、`physics_covers_all_steps()`。

## 5. 预算与降级

每帧子步数、每子步接触数、work 三项都在调度/物理各自 fail-closed：

- 时钟侧：`max_pending_nanos` → `max_substeps_per_frame` → work 上限顺序夹取，被拒步数分别记到
  `StepDrops { pending_nanos, substeps, work }`，且**当期不补**（`residual = admitted % step`）；
- 物理侧：`max_substeps_per_frame`（`SdfPhysicsBudgetKind::SubSteps`）、`max_contacts`、`max_work`
  在组件写入之前拒绝。

长停顿用例：5 秒停顿 → 请求 300 步 → 准入 250 ms（15 步）→ 子步 cap 8 → 实跑 8 步，
`drops.substeps = 7`、`drops.pending_nanos = 4_750_000_000`、`seal.dropped_steps = 292`
（请求 300 − 实跑 8，含未准入的 285 步）。

## 6. 证据（`text/unit/fixed_step_substeps.rs`，10 项）

`LedgerBody` 用与物理屏障同构的账本（`expected_next_id`，票号不符即 `Err`）证明契约：

| 用例 | 断言 |
| --- | --- |
| `two_step_frame_announces_once_and_runs_two_physics_steps` | 一次 plan、2 次物理、id `[1,2]`、`start_nanos` 递增、封帧 complete |
| `one_step_frame_keeps_the_single_step_behaviour` | 1 步帧：物理/模拟/流式各 1 次（回归） |
| `two_steps_in_one_frame_equal_two_single_step_frames` | 位置/速度逐位相同、步号/起点/间隔逐字段相同 |
| `streaming_stride_decimates_but_physics_covers_every_step` | 物理 3 次、流式 2 次、id 不被降频影响 |
| `long_stall_runs_only_admitted_steps_and_counts_every_drop` | 300 请求 / 8 实跑 / `drops.substeps = 7` / 封帧 complete |
| `physics_id_mismatch_aborts_explicitly_and_leaves_state_unchanged` | 中止域 = Physics、`physics_steps = 0`、`drops.aborted = 3`、状态逐位不变、时钟步数退回 0 |
| `a_refused_frame_plan_retracts_all_of_its_steps` | 计划被拒 → 3 步全退、零物理调用、封帧 aborted |
| `idle_frame_announces_zero_steps_and_still_seals` | 0 步帧仍 announce + seal，且 `is_complete()` |
| `identical_timestamp_sequences_produce_identical_ledgers` | 两遍：报告/计划/封帧/步号/状态逐位相同 |
| `the_plan_and_every_step_use_the_same_interval` | plan 与每步 `dt_nanos` 一致、`step_id_of` 与 `step_id` 对齐 |

## 7. 数字

- `cargo test -p prism_world --features scene_host --offline`：lib **80**（基线 70，新增 10）+
  scene_transaction 21 + streaming_tick 38 = **139**；doc-tests 0。
- `cargo test -p prism_world_physics_bridge --offline`：**175 passed + 1 ignored + 1 doctest**。
- `cargo fmt -p prism_world_physics_bridge -p prism_world -- --check` 干净。
- clippy：`fixed_step.rs`、`lib.rs` 的改动行、两个新测试文件 0 告警；crate 内既有告警 5 条
  （`lib.rs:683/749` 多余限定、`scene_host.rs:1227`、`scene_host/persistence_bridge.rs:543`、
  `scene_host/regression_tests.rs:239`）原样保留。

## 8. 边界与决策点

- **跨 crate 不做类型共享**：`prism_world` 与 `prism_world_physics_bridge` 互不依赖，两个
  `Cargo.toml` 不在本轮写集内。调度侧用 `LedgerBody` 证明契约，物理侧用 `from_scheduler_step`
  接整数票号；真实胶水留给宿主 crate。
- **作废编号不对称（已文档化）**：调度侧中止会把绝对步号拨回，屏障侧 `next_step_id` 永不回退。
  两者各自自洽，但宿主必须把屏障票号当独立账本。统一需要共享 crate，故不在本轮。
- **`StepIndex::step_id()` 而不是新字段**：`StepIndex` 只在 `fixed_step.rs` 内部构造，加字段会破坏
  「绝对下标即真值」的不变量；用派生方法保证 `absolute + 1` 恒等于票号。
- **`FramePass` / `FramePlan` 并存**：帧级流式 pass 沿用既有 `FramePass`，新契约只新增计划与封帧，
  不重命名既有类型，避免无谓破坏。
- **未覆盖**：把 `begin_frame`/`end_frame` 接进 `StreamingTickDriver` 的五阶段 tick（跨 crate 胶水）、
  多线程求解、GPU 侧。
