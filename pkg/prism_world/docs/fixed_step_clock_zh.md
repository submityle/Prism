# prism_world 固定步长时钟与子步调度设计

- 版本：v0.1（首个切片：整数微秒/纳秒时钟 + 子步调度 + 插值时基 + 三项 fail-closed 预算）
- 适用引擎：Prism（`edition 2024`，`no_std + alloc`，纯 CPU、无 runtime 依赖、无浮点）
- 状态：**SHIPPED**（实现 + 专项测试；`cargo test -p prism_world --features scene_host` 现
  lib 70 / scene_transaction 21 / streaming_tick 38，合计 129 passed，doc-tests 0）
- 关联：`pkg/prism_world/docs/streaming_tick_design_zh.md`（五阶段流式 tick）、
  `pkg/prism_world/docs/scene_unified_reload_transaction_zh.md`（原子提交事务）
- 回链模块：`pkg/prism_world/src/fixed_step.rs`、`pkg/prism_world/text/unit/fixed_step.rs`、
  `pkg/prism_world/text/unit/streaming_tick.rs`（集成用例）

## 1. 缺口与目标

v0.3 为止的世界层有一个贯穿全栈的错误假设：**一次 `tick` 调用 = 一个 tick**。

- `StreamingTickDriver::tick` 内部只有 `self.tick = self.tick.saturating_add(1)`，没有真实时间输入；
- `hlod_tick::tick_with_hlod`、`scene_transaction::reload_cells_and_trees_atomic` 同理；
- 物理侧 `prism_world_physics_bridge` 的 ECS 系统跑在 `Phase::FixedUpdate`，`SdfPhysicsCommitBarrier`
  用「committed 帧 != frame 即报错」保证一帧只积分一次。

于是变帧率下 `FixedUpdate` 的步长会跟着帧间隔漂移：144 Hz 显示器上物理积分步长是 60 Hz 的一半，
帧率抖动直接变成物理不一致；而单帧长停顿（编辑器断点、窗口拖拽、GC 卡顿）会让一次调用吞掉
5 秒的模拟时间，或者反过来让模拟时间永久落后。

本切片把「时间推进」从调用方手里收回来，固定成三件事：

1. **固定步长时钟**：输入真实经过时间（`u64` 纳秒），输出本帧应执行的固定步数、剩余累加器、
   插值 alpha；全程整数，不丢精度，不出现浮点漂移。
2. **子步调度**：把 N 个固定步与物理/模拟/流式 tick 串起来——物理每子步跑，流式/HLOD 按策略降频，
   且同一时间序列两遍产生逐字段相同的报告。
3. **插值时基**：给出「上一子步状态 + 当前子步状态 + alpha + 该采样所属的真实时刻」。
4. **三项 fail-closed 预算**：单帧最大子步数 / 单帧最大工作量 / 最大挂起时间，超限显式降级并计数，
   绝不允许无限追帧。

不在本切片内：具体组件插值（渲染侧往哪个 `Transform` 写）、`prism_world_physics_bridge` 的实际
积分、流式 IO 的降频策略调参。

## 2. 整数口径与时钟算法

### 2.1 时间单位

| 常量 | 值 | 用途 |
|---|---|---|
| `NANOS_PER_MILLI` | `1_000_000` | 预算、文档里的毫秒换算 |
| `NANOS_PER_SECOND` | `1_000_000_000` | 速率换算 |
| `ALPHA_ONE` | `1 << 16`（65536） | alpha 的 Q16.16 定点 1.0 |

时钟只认 `u64` 纳秒，**不接受 `f32`/`f64`**：浮点在 5 秒量级的累加器上会因为尾数位不够而丢精度，
且不同目标端（x86 / aarch64 / wasm）的合入顺序会让 `+= dt` 产生不同的残差，破坏确定性。

`step_nanos_for_rate(hertz: u32) -> Option<u64>` 只做**截断除法**（`NANOS_PER_SECOND / hertz`）：
60 Hz → `16_666_666`（真实 16_666_666.66…）。截断而不是四舍五入，是为了保证
`steps * step_nanos ≤ elapsed`——模拟时间**永远不超前**于真实时间，超前的部分只能留在累加器里。

### 2.2 每帧推进

`FixedStepClock::advance(now_nanos) -> Result<FixedStepAdvance, FixedStepError>`：

```
第一帧（last_time 为空）：记录 origin，frames += 1，0 步，acc = 0，alpha = ZERO
now < last              ：Err(NonMonotonic { last, now })，regressions += 1，frames 不增，其余不动
now == last             ：idle 帧，frames += 1，delta = 0，0 步，acc / alpha 原样保留
否则                     ：delta = now - last
                          pending = acc + delta            （饱和加法）
                          admitted, dropped_pending = min(pending, max_pending_nanos)
                          requested = admitted / step
                          planned   = min(requested, max_substeps_per_frame, work_capped_steps())
                          executed  = planned
                          residual  = admitted % step      ← 关键：先取模，再算 alpha
                          acc       = residual
                          alpha     = FixedAlpha::from_ratio(residual, step)
```

三个设计点值得单独说明：

1. **`residual = admitted % step` 而不是 `admitted - executed * step`**。两者在没触发上限时相同；
   一旦 `max_substeps_per_frame` 把 `executed` 从 300 砍到 8，后者会把「300 - 8 = 292 步」整整
   4.87 秒残留在累加器里，下一帧全部补回来——正是任务书禁止的**追帧雪崩**。取模版本把「被拒的步」
   显式记到 `drops`，累加器只保留一个真分数，下一帧依旧只推进 1 步。
2. **守恒式**（每个非倒退帧都成立，测试用 `assert_frame_invariants` 逐帧断言）：

   `acc_before + delta == executed * step_nanos + acc_after + drops.nanos`

   其中 `drops.nanos = dropped_pending_nanos + denied_substeps * step + denied_work * step`
   （饱和加法，绝不回绕）。这条式子是「整数不丢精度」的可执行定义：模拟时间 + 挂起时间 + 丢弃时间
   = 真实时间，1 纳秒都不许漏。
3. **时间倒退显式报错，不静默计 0 步**。选报错而非静默的原因：倒退几乎总是调用方的 bug
   （两路时钟混用、`Instant` 与自定义时间源混用、测试里时间源回绕）。静默计 0 步会让世界静默停滞
   且难以定位；报错则把 `last`/`now` 都带出来，调用方可以**显式**决定是否 `regressions` 之后继续。
   倒退帧不改动 `steps`/`acc`/`alpha`，也不计入 `frames`。

`FixedStepError` 覆盖五种配置错误与一种运行期错误：
`ZeroStepNanos`、`ZeroSubstepBudget`、`ZeroWorkPerSubstep`、`PendingBudgetBelowStep { pending_nanos, step_nanos }`、
`NonMonotonic { last, now }`（`impl Display + core::error::Error`，`no_std` 下可用）。

`pending` 必须 ≥ 一个步长：否则 `max_pending_nanos` 每帧都只能准入 < 1 步，时钟永远不会前进，
属于配置死锁，构造期就 `Err`（`FixedStepBudget::validate`）。

## 3. 公开 API

| 项 | 语义 |
|---|---|
| `FixedStepClock::new(step_nanos, budget)` / `for_rate(hertz)` | 构造，校验预算，失败返回 `FixedStepError` |
| `FixedStepClock::advance(now_nanos)` | 推进到 `now`，返回 `FixedStepAdvance`（见 §2.2） |
| `FixedStepAdvance` | `frame` / `origin` / `idle` / `delta_nanos` / `admitted_nanos` / `steps_requested` / `steps_executed` / `first_step` / `accumulator_nanos` / `alpha` / `drops`；`dropped_steps()` / `last_step()` / `is_degraded()` |
| `FixedStepClock` 查询 | `step_nanos` / `budget` / `accumulator_nanos` / `steps` / `frames` / `drops` / `idle_frames` / `regressions` / `alpha` / `simulated_nanos` / `presentation_nanos` / `last_time_nanos` |
| `FixedStepClock::abandon_unexecuted_steps(steps)` | fail-closed 回撤：把已计划但没执行的步退回累加器并计入 `drops.aborted` |
| `FixedAlpha` | Q16.16 定点：`from_q16` / `from_ratio` / `q16` / `lerp_u64` / `is_zero` / `is_one`；`ZERO` / `ONE` |
| `StepDrops` | `substeps` / `work` / `pending_nanos` / `aborted` / `nanos`，`NONE`，`is_degraded()`，`saturating_add` |
| `FixedStepBudget` | `max_substeps_per_frame` / `max_work_units_per_frame` / `max_pending_nanos` / `work_units_per_substep`；`DEFAULT` = 8 / 4096 / 250 ms / 1 |
| `SubStepScheduler` | `new(clock)` / `with_streaming_stride(n)` / `runs_streaming(substep, steps)` / `advance(now, body)` / `clock()` / `clock_mut()` |
| `SubStepBody` | `physics_step(StepIndex)`（必须实现）、`simulation_step(StepIndex)`、`streaming_pass(FramePass)`（默认 `Ok`） |
| `SubStepOutcome` / `FrameStepReport` / `FrameAbort` | 帧报告或中止载荷（`Box` 包装，避免撑大 `Result`） |
| `InterpolationFrame` / `SubStepStates` | 插值视图与双缓冲状态容器（§6） |

## 4. 补步上限与降级

三项预算独立生效，**全部 fail-closed**：超限只能少推进，不能多推进，且每一次拒绝都必须落到计数上。

| 预算 | 触发点 | 降级表现 | 计数 |
|---|---|---|---|
| `max_pending_nanos` | `acc + delta` 超过 250 ms | 只准入 250 ms（+ 上一帧残差），其余直接丢弃 | `drops.pending_nanos` |
| `max_substeps_per_frame` | `requested > 8` | 只执行 8 步，其余丢弃 | `drops.substeps` |
| `max_work_units_per_frame` / `work_units_per_substep` | `requested > work_capped_steps()` | 只执行到工作量上限 | `drops.work` |

钳制顺序固定为 **pending → substeps → work**（先按挂起时间裁到 250 ms，再按子步数、再按工作量），
所以 `steps_requested` 是「时间上该走几步」、`steps_planned` 是「三项预算后能走几步」，
两者的差就是丢弃量，分账互不重叠。

`DEFAULT` 的取值理由：8 步 = 60 Hz 下 133 ms 的模拟量，足够吸收 100 ms 级 GC 停顿而不降级；
4096 work units 是流式 tick 一个阶段量级的上限（`StreamingFrameBudget` 的默认档位同数量级）；
250 ms 是「比任何一帧都长、但比一次断点短」的分界——超过 250 ms 的停顿应当是**放弃**模拟时间，
而不是把 250 ms 之后的 4.75 秒平摊到后续 285 帧里慢慢补。

5 秒停顿的实测（`five_second_stall_is_capped_and_counted`）：

```
delta  = 5_000_000_000 ns          requested = 300 步
admitted = 250_000_000 ns          drops.pending_nanos = 4_750_000_000
planned  = 8 步（被 max_substeps_per_frame 砍 7 步 → drops.substeps = 7）
executed = 8 步                    acc = 10 ns
drops.nanos = 4_750_000_000 + 7 * 16_666_666 = 4_866_666_662
守恒：8 * 16_666_666 + 10 + 4_866_666_662 = 5_000_000_000 ✓
下一帧（+16_666_666 ns）→ 只执行 1 步，不雪崩
```

## 5. 子步调度结构

```
SubStepScheduler::advance(now, body)
  ├─ clock.advance(now) ── Err(e) → SubStepOutcome::Rejected(e)     // 倒退/未初始化
  ├─ for substep in 0..steps_executed:                              // 固定步，串行
  │    ├─ body.physics_step(StepIndex { frame, substep, absolute, start_nanos, dt_nanos })?
  │    ├─ body.simulation_step(StepIndex)?                          // 默认 Ok
  │    └─ if runs_streaming(substep, steps)
  │           body.streaming_pass(FramePass { frame, steps, alpha, presentation_nanos })?
  │       └─ 任一 Err(e) → 回撤未执行步（abandon_unexecuted_steps）→ SubStepOutcome::Aborted(..)
  └─ SubStepOutcome::Frame(FrameStepReport { steps_planned, steps_executed, steps_aborted, ... })
```

- **物理每子步**：`physics_step` 是 `SubStepBody` 的必选方法，没有默认实现——编译期就堵住
  「忘了跑物理」。
- **流式/HLOD 降频**：`streaming_stride` 决定在哪些子步跑帧级 pass。
  `0`（默认）= 只在最后一个子步跑一次；`n > 0` = 每 n 个子步跑一次，且**最后一个子步永远跑**
  （`runs_streaming` 里 `position.is_multiple_of(stride) || position == steps`），保证一帧至少一次流式推进。
- **确定性**：所有输入都是整数，所有顺序都是固定下标，没有哈希表遍历、没有并行、没有 wall clock。
  同一 `[now_nanos]` 序列喂两遍，`FrameStepReport`/`StepIndex`/`FramePass` 逐字段相等
  （`identical_timestamp_sequences_produce_identical_reports`，1200 帧抖动序列比对）。
- **与五阶段流式 tick 的接缝**：`StreamingTickDriver` 的阶段⑤ `Physics` 现在**不允许**再积分——
  物理已经由调度器在子步里跑完了。新提供的 `SchedulerOwnedPhysics`（`#[cfg(feature = "scene_host")]`）
  实现 `StreamingPhysicsHook`，只计数不步进，接进 `driver.tick(..., &mut hook)` 即可。
  集成用例 `substep_scheduler_drives_the_streaming_tick_once_per_frame` 用真实 `StreamingTickDriver`
  验证：30 Hz 输入下每帧 2 次 `physics_step` + 1 次 `streaming_pass`，`driver.tick_index()` 每帧 +1，
  `SchedulerOwnedPhysics::calls()` 每帧 +1（即阶段⑤被吞掉，不会二次积分）。

`FrameStepReport` 把三类计数分开（`physics_steps` / `simulation_steps` / `streaming_passes`），
便于断言「物理步数 == 执行步数」「流式次数 == ceil(steps / stride)」。

## 6. 插值接口

```rust
let Some(frame) = states.frame(clock.alpha(), clock.presentation_nanos()) else { /* 状态不足两帧 */ };
let rendered = frame.sample(|previous, current, alpha| alpha.lerp_u64(*previous, *current));
```

| 项 | 语义 |
|---|---|
| `SubStepStates<S>::push(state)` | 每个**固定步**结束推进一次；保留 `previous` / `current` 双缓冲 |
| `SubStepStates::frame(alpha, presentation_nanos)` | 至少两个状态时才产出 `InterpolationFrame` |
| `InterpolationFrame::{previous, current, alpha, presentation_nanos}` | 渲染插值的三要素 + 时间基准 |
| `InterpolationFrame::sample(closure)` | 由调用方决定怎么混合（浮点变换、骨骼矩阵、Q16 标量皆可） |
| `FixedAlpha::lerp_u64(previous, current)` | 参考实现：`previous + (current - previous) * alpha / 65536`，`i128` 中算，避免溢出 |

时间基准的可断言性：`presentation_nanos` 恒等于 `steps * step_nanos + accumulator_nanos`，
也就是**这一帧被推进到的真实时刻**。渲染侧拿它做「世界时间戳」，可以断言
`frame2.presentation_nanos - frame1.presentation_nanos == 本帧真实 elapsed`（误差 = 累加器差，恒 < 1 步）。
alpha = `acc / step`，取值 `[0, 1)`（Q16.16 截断，所以最大是 `65535`，不会取到 `ONE`）。

## 7. 可执行证据

全部在 `pkg/prism_world/text/unit/fixed_step.rs`（18 个 `#[test]`）+ `text/unit/streaming_tick.rs`
（1 个集成 `#[test]`）。`STEP_60 = 16_666_666`，`FRAME_30 = 33_333_333`。

| 用例 | 断言 | 真实数字 |
|---|---|---|
| `sixty_hertz_input_runs_one_step_per_frame` | 每帧 1 步，累加器恒定 0 | 600 帧 → 600 步，模拟 9_999_999_600 ns，每帧 `acc = 0`、`alpha = ZERO` |
| `thirty_hertz_input_runs_two_steps_and_carries_one_nanosecond` | 每帧 2 步，1000 帧无漂移 | 1000 帧 → 2000 步，`acc = 1000 ns`，模拟 33_333_332_000 ns，`alpha.q16() = 3`；守恒 2000×16_666_666 + 1000 = 33_333_333_000 = 真实总时间 |
| `jittered_intervals_keep_steps_consistent_with_total_time` | 16.6±3 ms 抖动下总步数与总时间一致 | 1200 帧（12 个偏移循环）→ 总时间 20_199_999_200 ns、1212 步、`acc = 8 ns`；`1212 × 16_666_666 = 20_199_999_192`，**误差 8 ns = 0 µs**（< 1 个步长 16_667 µs），零降级 |
| `five_second_stall_is_capped_and_counted` | 补步封顶 + 丢步计数 + 不雪崩 | 见 §4：requested 300 / executed 8 / `dropped_steps = 292` / `drops.nanos = 4_866_666_662`；下一帧 1 步 |
| `non_monotonic_timestamp_reports_last_and_now` | 时间倒退显式报错 | `Err(NonMonotonic { last: 10 ms, now: 5 ms })`；`steps`/`acc`/`frames` 不动，`regressions = 1`；恢复后与孪生时钟逐字段相等 |
| `zero_delta_frame_is_idle_and_keeps_the_accumulator` | 零步帧不吞掉残差 | `idle = true`，`steps_executed = 0`，`acc` 与 `alpha` 前后相同，`idle_frames = 1` |
| `first_timestamp_only_establishes_the_origin` | 首帧不产生步 | `origin = true`，`steps_executed = 0`，`acc = 0`，`frames = 1` |
| `substep_ceiling_reduced_by_one_denies_one_step` | 子步预算减一被拒 | `delta = 49_999_998`（3 步）→ `executed = 2`，`drops.substeps = 1`，`drops.nanos = 16_666_666` |
| `work_ceiling_reduced_by_one_denies_one_step` | 工作量预算减一被拒 | work 2 units / 2 per step → `executed = 1`，`drops.work = 2`，`drops.nanos = 33_333_332` |
| `pending_ceiling_reduced_by_one_denies_one_nanosecond` | 挂起时间预算减一被拒 | `max_pending = 49_999_997` → `executed = 2`，`drops.pending_nanos = 1`，`acc = 16_666_665` |
| `physics_runs_per_substep_and_streaming_once_per_frame` | 每子步物理、每帧一次流式 | 3 步帧 → `physics_steps = 3`、`streaming_passes = 1`；`StepIndex.absolute` = 0,1,2 且 `start_nanos` 连续 |
| `streaming_stride_decimates_but_always_runs_the_last_step` | 降频但不漏帧末 | stride 2 / 3 步 → `streaming_passes = 2`；stride 4 / 3 步 → 仍在最后一步跑 1 次 |
| `interpolation_frame_exposes_previous_current_alpha_and_time_base` | 插值三要素 + 时基 | `previous = 1000`、`current = 2000`、`alpha = 1/2` → `sample` 得 1500；`presentation_nanos = 12_345` |
| `physics_failure_retracts_unexecuted_steps` | 失败回撤，无半提交 | 第 1 步失败 → `steps_planned = 3`、`executed = 1`、`steps_aborted = 1`、`drops.aborted = 2`、`drops.nanos = 33_333_332`；时钟 `steps = 1` |
| `abort_attributes_the_failing_domain` | 失败域可归因 | 模拟失败 → `abort.domain = Simulation`；流式失败 → `Streaming`，且物理已跑 2 步 |
| `identical_timestamp_sequences_produce_identical_reports` | 两遍确定性 | 同一 1200 帧抖动序列跑两遍：`reports` / `physics` / `streaming` 三向量逐元素相等，并额外断言聚合值 1212 步 |
| `invalid_configuration_fails_closed` | 非法配置构造期失败 | 4 种零值 + `pending < step` 全部 `Err`，且对应 `Display` 文案非空 |
| `alpha_endpoints_and_blend_are_exact` | alpha 端点精确 | `ZERO.q16() = 0`、`ONE.q16() = 65536`、`from_ratio(1,2).q16() = 32768`、`lerp` 端点不动 |
| `substep_scheduler_drives_the_streaming_tick_once_per_frame`（集成） | 真实驱动接进调度 | 30 Hz 两帧 → 4 次物理、2 次流式；`tick_index()` = 1,2；`hook.calls() = 2`；`presentation = 66_666_666` |

## 8. 已知边界与后续

未完成（本切片刻意不做）：

1. **真实积分**：`physics_step` 的实际内容在 `prism_world_physics_bridge`，本切片只给时基与顺序契约。
   接进去需要把 `SdfPhysicsCommitBarrier` 的「一帧一次」换成「一子步一次」，属于下一个切片的破坏性变更。
2. **HLOD 降频策略**：`streaming_stride` 是常量步长，不是自适应（例如按 IO 队列深度动态放宽）。
   接口留了 `runs_streaming(substep, steps)` 可覆盖，但没提供策略实现。
3. **插值的组件级语义**：只给 `previous`/`current`/`alpha`，没有 `Transform`/骨骼的批量插值通道。
4. **`prism_world_runtime` 的时间源**：目前要求调用方自己把 `Instant` 差转成 `u64` 纳秒；
   没有内置的单调时钟适配（`no_std` 下不引入 `std::time`）。

决策点（可能被推翻，先记录理由）：

- **倒退报错而不是计 0 步**：静默会掩盖时间源混用的 bug；代价是调用方必须处理 `Err`。
- **截断而非四舍五入**：保证模拟时间不超前于真实时间，误差单边积累（60 Hz 下每步 0.66 ns）。
- **`max_pending_nanos` 默认 250 ms 而非 1 s**：长停顿应当丢时间，不该用后续帧偿还。
- **`streaming_stride = 0` 表示「每帧末一次」**：避免 API 里出现「0 表示禁用」的歧义——
  流式 tick 不允许被禁用，只能降频。
- **`FrameAbort` 用 `Box`**：`SubStepOutcome` 里嵌入完整 `FrameStepReport` 会让每个 `Result`
  变胖（约 200 字节），`Box` 只在失败路径分配。
