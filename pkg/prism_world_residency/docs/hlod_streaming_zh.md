# HLOD 层级选择与驻留请求

日期：2026-12-31

## 权威与用途

`prism_world_residency::HlodStreamingSelector` 把已有的 HLOD 声明（`HlodCluster` / `HlodLevel`）接上驻留与流式：输入视点、cluster 表（含世界位置与每级 work）与上一帧的驻留账本 `HlodStreamingState`，输出一帧的选择摘要与驻留/流式请求。它不拥有场景真相：cluster 身份、层级声明、资产句柄都来自 `HlodCluster`，本层只派生「每个 cluster 现在该显示哪一级、需要发哪些请求、哪些被推迟」。

这一层是 `StreamingTickDriver`（`pkg/prism_world/src/streaming_tick.rs`，sector 粒度）的 HLOD 侧对应物，沿用同一相位叙事：**派生 → 准入 → 提交**，完成回填由调用方在 IO 完成后调 `mark_ready` 送回。本切片不做 sector 与 cluster 的统一调度接线，也不发真实 IO。

账本 `HlodStreamingState` 是唯一可变输入，以稳定 `cluster_id` 为键、`BTreeMap` 为序，因此调用方把 cluster 表换序不改变任何结果。层级槽位只有两种状态：`Requested`（已请求、可占位、不可显示）与 `Ready`（已驻留、可显示）。

## 选择与滞回

距离用整数世界单位：`hlod_distance_units` 以 `u128` 累加三个 `i32` 差值的平方，`min(u64::MAX)` 后取 `isqrt`（`sqrt(u64::MAX) == u32::MAX`，不会溢出），再夹到 `u32`。没有浮点，所以同输入逐位可复现。

每个 cluster 每帧计算三个层级：

- `candidate_level = level_for_distance(distance)`：纯距离结论，`enter_distance` 驱动，无滞回。
- `target_level = transition_target(distance, display)`：带滞回的目标。统一宽度 `w` 时，从 `display` 出发的升级要 `distance ≥ boundary + w`，降级要 `distance + w < enter_distance(display)`，因此 `display` 的安全带恰为 `[b - w, b + w - 1]`。
- 实际切换还要求 `target_level` 已经 `Ready`，否则保持 `display` 并记为 `AwaitingAsset`。

决定「什么时候不动」的理由是显式枚举 `HlodDecisionReason`：`Stable`（距离结论与目标一致）、`Hysteresis { candidate }`（带内保持，`candidate` 是纯距离会选的级）、`AwaitingAsset { target }`（目标级未就绪）、`TransitionBudget { target }`（目标级已就绪但本帧切换预算用尽）、`Switched { from, to, direction }`（本帧提交，方向为 `Initialize` / `Refine` / `Coarsen`）。因此「本帧不动」不是沉默，而是可断言的记录。

## 请求生成

请求是 `asset_key + 优先级 + 截止期 + work`，外加 `Load`/`Release` 类型。优先级不单独存字段，直接由 `HlodUrgency` 派生（`Critical=3 > Crossfade=2 > Prefetch=1 > Release=0`），避免两处漂移。

装载集合 `wanted` = `{target}`（当 `display != target`）∪ `{candidate}`（当 `candidate != target`，即带内提前预取另一半）∪ 投机预取（`distance + prefetch_margin` 已够到 `target+1` 的 `enter_distance` 时取 `target+1`）。三层语义：

- 已有 `Ready` 时，目标级/候选级是 `Crossfade`（换层不空档），其余是 `Prefetch`（投机）；完全没有 `Ready` 时一律 `Critical`（引导装载，必须尽快），截止期就是本帧。
- 正在过渡的层算占位：`wanted` 里已经在账本中（无论 `Requested` 还是 `Ready`）的层**不重复请求**，因此同一状态连续多帧只产生一次请求。
- 截止期是 `tick + grace`：`Critical`/`Release` 为 0，`Crossfade` 为 `crossfade_grace_ticks`，`Prefetch` 为 `prefetch_grace_ticks`（配置强制 `prefetch ≥ crossfade`）。截止期只是建议：选择器从不因为截止期过期而重发同一请求。

请求顺序是确定性的：`Load` 按优先级降序、再按距离升序、再按 `cluster_id`、再按 level 升序；`Release` 按 `(cluster_id, level)` 升序排在装载之后。

### 降级不空档如何保证

三道独立闸门，缺一不可：

1. **切换闸门**：只有 `target_level` 已 `Ready` 才允许写 `display`，所以「显示一级还没到货的资产」这条路径不存在。
2. **占位闸门**：未就绪的目标级以 `Requested` 驻留，既不显示也不驱逐，`display` 在这段时间保持旧级。
3. **释放闸门**：本帧只释放「既不在 `wanted`、也不是 `display`、也不在 `display` 滞回带内的相邻级」的槽位；并且若某 cluster 本来有 `Ready` 级而释放后不再有任何 `Ready`，则整个 cluster 本帧不释放（`has_ready() && !keeps_ready` 直接跳过）。因此 0 → 2 的降级里，level 0 只有在 level 2 就绪并提交之后那一帧才会收到 `Release`。

第三道闸门里的「滞回带内相邻级保留」同时是抗抖动机制：`display` 的带 `[enter(display) - w(display), enter(display+1) + w(display+1))` 覆盖期间，`|level - display| ≤ 1` 的已驻留层不释放。相机在带内往返时，cross-fade 的两半都留在内存里，既不会切换也不会反复请求/释放同一资产。代价是已驻留的相邻级会被多保留到摄像机离开该带（每个 cluster 至多 3 个层，且只保留已经驻留的，不会主动装载）。

## 四项预算

`HlodStreamingBudget` 四项 limit（每项至少 1，否则 `InvalidConfig`），fail-closed：

| 预算 | 超限行为 |
| --- | --- |
| `max_clusters` | 结构性上限，直接 `Err(CountBudgetExceeded)`，不派生任何 cluster |
| `max_transitions` | 按 (距离升序, `cluster_id` 升序) 提交到上限，其余记 `deferrals.transitions` |
| `max_requests` | 装载与释放共享同一配额，超出记 `deferrals.requests` |
| `max_work` | 只对装载计费（释放 work 为 0），超出记 `deferrals.work` |

`HlodAdmission::Defer` 裁剪并如实计数；`HlodAdmission::Strict` 则在任何裁剪发生时整体 `Err(Deferred { kind })`。两种模式都安全：所有可失败步骤（派生、预算裁决）都在提交之前，提交阶段本身不可失败，所以被拒绝的一帧**账本逐位不变**，不会留下半份结果（半个 cluster 已写 `Requested`、另一个没写这类状态）。

预算之外没有隐式上限：cluster 数由 `max_clusters` 兜住，`work` 是调用方给的每级逻辑工作量，不是 CPU 时间承诺。

## 可断言与确定性

`HlodStreamingPlan` 全整数，因此可 `derive Eq`：同一输入（视点、cluster 表内容、账本）两遍逐位相等，`digest()` 给出 FNV-1a 折叠后的 `u64`，便于跨进程比对而不留整份计划。选择摘要按 `cluster_id` 升序输出，与输入顺序无关。

`text/unit/hlod_streaming.rs` 的十项证据（`cargo test` 里以 `hlod_streaming_tests::` 前缀出现）：

| 测试 | 断言 |
| --- | --- |
| `single_cluster_advance_switches_at_enter_distance_plus_width` | `distance` 5 步进 0→300：`candidate_level` 逐帧等于 `level_for_distance`；`display` 单调不减且不超过 `candidate`；切换恰在 `d=110` 与 `d=210`（`enter + width`），方向都是 `Coarsen`；带内 `Hysteresis { candidate: 1 }` 恰好 2 帧 |
| `twenty_round_trips_inside_the_band_never_switch` | 先在带内升级到 level 1，再在 `[90, 109]` 往返 20 次共 40 帧：切换 **0** 次、请求 **0** 条（带内相邻级保留），末态 `{0, 1}` 都驻留 |
| `transition_budget_clips_switches_and_counts_deferrals` | 4 个等距 cluster、`max_transitions = 1`：当帧只切 1 个（`cluster_id` 最小者），`deferrals.transitions == 3`，被推迟者 `from == to == 0` 且理由为 `TransitionBudget { target: 2 }`；随后每帧 1 次、4 帧内全部到位 |
| `downgrade_never_opens_a_residency_gap` | 0 → 2 瞬移：帧 1 只发 level 2 装载并 `AwaitingAsset`，帧 2 无请求（占位不重发），帧 3 完成回填后才切换并 `Release` level 0；每帧都断言至少一级 `Ready`，末态只剩 `{2}` |
| `steady_state_requests_an_asset_exactly_once` | 同状态连续 10 帧：`Load` 请求总数 **1**；回填后下一帧 `Initialize` 提交，其后 9 帧零请求且 `Stable` |
| `every_budget_rejects_one_less_without_partial_state` | 四项各减一：`Clusters` 返回 `CountBudgetExceeded { required: 2, limit: 1 }`；其余三项在 `Strict` 下各返回对应 `Deferred`，且账本与事前 clone 逐位相等；`Defer` 下各只产生 1 条 deferral，被裁剪 cluster 无 `Requested` 槽位 |
| `cluster_order_and_replay_are_bit_identical` | 6 个不同距离的 cluster（含投机预取）正序/逆序/旋转 3 位与重放：计划、`digest`、末态账本全部相等；摘要按 `cluster_id` 升序 |
| `band_placeholder_is_requested_once_and_never_released` | `d=105` 带内：请求 level 1（`Crossfade`、优先级 2、`deadline = tick + crossfade_grace`、work 2、`asset_key` 正确）；后续 5 帧零请求、level 1 保持 `Requested`、`display` 仍是 0 |
| `requests_are_ordered_by_priority_then_distance` | 全新 cluster 的引导装载（`Critical`、3、本帧到期）排在 `Crossfade`（2、`+2`）之前，`Prefetch`（1、`+8`）最后；`work_used` 为三者之和 |
| `cluster_decisions_are_addressable_by_identity` | 选择摘要按身份可取：新 cluster 只占一个 `Requested` 槽位且 `display` 为空；热启动 cluster 保持其种子级 |

## 复现入口

```sh
CARGO_TARGET_DIR=/private/tmp/prism-t-hlod CARGO_PROFILE_DEV_DEBUG=0 \
  CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
  cargo test -p prism_world_residency --offline
CARGO_TARGET_DIR=/private/tmp/prism-t-hlod CARGO_PROFILE_DEV_DEBUG=0 \
  CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
  cargo clippy -p prism_world_residency --all-targets --no-deps --offline -- -D warnings
cargo fmt -p prism_world_residency -- --check
```

当前实测：lib 单测 145 通过（既有 135 + 本切片 10）、`scatter_brush_index` 16 通过、doc-test 1 通过；clippy 在 `-D warnings` 下零告警。

## 边界

- 不接线 `StreamingTickDriver`：sector 与 cluster 的统一调度、真实 IO 提交、完成事件分发仍在调用方。
- 不重算 HLOD 烘焙：代理几何与材质仍由 `hlod_bake` 产生，本层只消费 `asset_key`。
- 不做跨 cluster 的全局最优：预算是每帧贪心裁剪，不追求「本帧总代价最小」的组合最优，理由是确定性优先且调用方需要可枚举的推迟理由。
- `Release` 只记账本与请求，不保证底层资产立刻可回收；引用计数与延迟回收在上层。
