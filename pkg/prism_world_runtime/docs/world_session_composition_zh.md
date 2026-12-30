# 世界会话：把五个子系统组合成一个可断言的生命周期

日期：2026-12-31。状态：**SHIPPED**（`WorldSession` + 18 个可执行证据；默认 224 lib、`streaming_tick` 251 lib、`streaming_tick scene_templates` 309 lib 全绿）。

本页记录 `pkg/prism_world_runtime/src/session.rs` 的组合契约：把「资产容器 provider + 流式 IO + 流式 tick 驱动 + HLOD 装载 + 场景模板桥接」拼成一个会话对象，并明确每一步失败归属哪个子系统、失败后会话还能不能用。

## 为什么组合层要独立成对象

五个子系统各自已有单测，但「它们一起跑」时的三个问题没人回答：

1. **副作用与报告不一致**：驱动报 `stats.committed`，宿主是否真装了这些 cell，只有会话能同时看到两侧。
2. **错误归属**：`SceneEcsHostError`、`HlodHostError`、`HlodProviderError`、`SceneTemplateBodyError` 四套错误混在一起时，调用方无法判断该重试、该换相机还是该 abort。
3. **生命周期**：`SceneEcsHost` 借用 `&mut World`，会话必须把「打开时装了什么、关闭时释放了什么」做成可断言的账。

`WorldSession<'world, 'state, P, I, T, H>` 持有 `StreamingTickDriver<'world, 'state, P, I, T>`、`HlodTickHost<H>`、`mounts: BTreeMap<SectorId, MountEntry>`、`reports: Vec<SessionFrameReport>` 与 `close_report: Option<SessionCloseReport>`；依赖方向仍是 runtime → world，没有反向。

门控是 `#[cfg(all(feature = "streaming_tick", feature = "scene_templates"))]`，不是新 feature：`NestedSceneProvider` 只能从 `prism_scene` 命名，而 `prism_scene` 在 runtime 里只随 `scene_templates` 引入，且本任务禁改 `Cargo.toml`。

## 帧序

```text
open(config)          → 解析模板 → load_cell(mount)* → 建驱动 → seed 每个 cluster 的 level 0
tick(demanded, obs, now_nanos) → ① 预算 pre-flight → ② driver.tick_with_hlod → ③ hlod_host.frame_admitted → ④ 报告入链
drain_reports()       → 取走自上次 drain 起的帧报告
close()               → unload(mount)* → cancel/release IO → frame_admitted(空 cluster) → 泄漏断言
```

**`frame_admitted` 是这次新增的桥**。`StreamingTickDriver` 的相位 ② 已经把准入的 cluster load 写进 section 队列并标成 `HlodLoadState::InFlight`（它的文档称这是 `io.submit` 的 cluster 孪生：驱动拥有准入决定，宿主拥有读取）。而 `HlodTickHost::frame` 只处理 `Pending` 条目——那是「手工驱动 section」的契约——于是组合场景里 load 永远停在 in-flight：`HlodHostFrame.loads` 为空、level 永不 ready、显示级永远停在 0。新增的 `HlodTickHost::frame_admitted` 与 `frame` 共用同一具躯干，只把「是否顺带排空 in-flight 条目」作为参数，因此：

| 调用方 | 入口 | 处理的队列状态 |
| --- | --- | --- |
| 手工驱动 section（既有单测、纯 HLOD 场景） | `frame` | `Pending` |
| 组合会话（驱动做准入） | `frame_admitted` | `Pending` + `InFlight` |

两次 `cargo test` 的既有 251 条测试全部照旧通过，说明 `frame` 的语义没有被改动。

## 错误归属

`SessionError` 不做泛型（`P::Error` 只出现在 `Host.detail` 的渲染里），每个失败都带三件东西：**哪个子系统**（`subsystem()`）、**走到哪一步**（`SessionHostFrontier`：`Open`/`Tick`/`Close`）、**能不能继续**（`disposition()`）。

| 变体 | 子系统 | frontier | disposition | 触发点 |
| --- | --- | --- | --- | --- |
| `Closed` | Session | — | Continue | 关闭后再 tick |
| `ClockRegression{previous,requested}` | Session | — | Continue | `now_nanos` 倒退 |
| `Budget(denial)` | Budget | — | Continue | 任一预算超限（见下） |
| `DuplicateMount{sector}` | Session | — | Continue | 配置里同一 sector 挂两次 |
| `NotMounted{sector}` | Session | — | Continue | 需求里有未挂载的 sector |
| `Host{frontier,fault,detail}` | Host | Open/Tick | Open→Abort，Tick→Continue | ECS/场景宿主失败 |
| `Hlod{frontier,fault,detail}` | Hlod | Open/Tick/Close | Abort | 代理读失败、section 拒绝、显示账本断档 |
| `Template(fault{guid,cause,detail})` | Template | — | Abort | 模板缺失/解码失败 |
| `ReportMismatch{sector}` | Session | — | Abort | 报告说提交了，宿主里没有 |
| `Leak(SessionLeak)` | Session | — | Abort | close 后仍有句柄/令牌/cell |

归属判定的两个细节：

- **IO 后端拒绝不是会话错误**。驱动把 submit/poll 失败记成 `StreamingSectorDeferral`（`cause = Provider`），帧仍然 `Ok`。会话把这批 deferral 按 `SessionDeferrals{io,host,budget}` 分桶：`Provider`/`PayloadMismatch` → `io`，`Commit` → `host`，`LaneShare`/`FrameBudget`/`SharedPool` → `budget`。所以「IO 坏了」在报告里看得见、在错误里看不见——这是引擎既有语义，不是遗漏。
- **帧内 HLOD 缺 level 也不升级为错误**。它落在 `HlodHostFrame.failures` 里，显示级留在旧值；只有 `HlodHostError`/`HlodResidencyError`（open 期 seed、tick 期断档）才成为 `SessionError::Hlod`。

## 生命周期

- **打开**：先解析所有 mount 的模板（失败时世界未被触碰），再逐个 `SceneHost::load_cell`，任一失败即 `rollback_cells` 已装载的那些；随后建驱动并 `seed` 每个 cluster 的 base level，失败走 `rollback_open`（卸载全部 mount、cancel/release 全部 IO、`frame_admitted(..., &[])` 清空 HLOD）。`SessionOpenReport` 记录 `mounted_cells/baseline_cells/hlod_clusters/hlod_seeded_levels/templates_resolved`。
- **关闭**：`closed` 先置位（后续 tick 一律 `Closed`），逐 mount `unload_cell`（`CellNotLoaded` 记入 `cells_already_absent` 而不是报错），`cancel_all()`/`release_all()`，再用 `frame_admitted` 传空 cluster 切片让显示账本释放全部 HLOD 句柄。随后**测量**而非假设：`retained_handles`、`pending_tokens`、`resident_len`、`loaded_cell_count - baseline_cells`、`io_stats().is_balanced()` 六项任一非零 → `SessionError::Leak`（携带全部六项快照）。
- **幂等**：第二次 `close()` 直接返回第一次的 `SessionCloseReport`（`close_report: Option` 的 `Copy` 值），不重复卸载、不重复计数。三次以上同样。

## 每帧报告

`SessionFrameReport` 把四个视角放进一个可以 `==` 比较的结构（`Clone, Debug, Eq, PartialEq`）：`tick/now_nanos/demanded_cells/bytes_declared`、驱动的 `stats: StreamingTickStats`、HLOD 的 `hlod: Option<HlodHostFrame>`、IO 的 `io: Option<StreamingCellIoStats>`、以及会话自己的 `committed_cells/live_cells/mounted_cells/deferrals`。

自洽校验做在写报告之前：`stats.committed` 的每个 sector 必须在该帧结束时仍能在 `host().loaded_cell()` 找到，否则 `ReportMismatch`——这时报告仍然入链（证据不丢），错误随帧返回。

引擎契约必须说清楚的一点：**驱动不负责首次装载**。`StreamingTickDriver` 文档写明「demanded sectors must already be resident: this driver streams *refreshes* of live cells」，相位 ④ 走的是 `reload_cells_and_trees_atomic`。所以「报告说装了 N 个 cell，宿主里真多 N 个」由两处证明：

1. `open` 的 `mounted_cells` 等于 `host.loaded_cell_count()`（打开即装载）；
2. 帧内 `committed` 的 cell 实例根实体**换代**（`SceneSpawn::resolve(LocalEntityId::new(0))` 前后 `Entity` 不同），未 committed 的不变——测试用的 provider 在 `stage_cell_reload` 里换 marker 与 StableGuid。

## 四项预算（fail-closed）

| 预算 | 定义 | 拒绝语义 |
| --- | --- | --- |
| `max_cells_per_frame` | 去重后、且确实挂载的 demanded sector 数 | `SessionError::Budget{kind:Cells}` |
| `max_bytes_per_frame` | 这些 sector 的 `CellManifest.io_bytes` 饱和和 | `kind: Bytes` |
| `max_hlod_requests` | `driver.hlod_queue().len() + clusters.len()`（帧前未决 + 本帧可能排队） | `kind: HlodRequests` |
| `max_handles` | `mounts.len() + io.retained_handles().len() + hlod.ledger().resident_len()`（帧前快照） | `kind: Handles` |

检查顺序固定 `cells → bytes → hlod_requests → handles`，先破先报，所以同时破两项时报告项稳定。检查发生在 `frames += 1`、`set_observer`、驱动 tick **之前**，拒绝时状态完全不变：帧计数不加、报告不入链、宿主不装、句柄不留——`a_denied_frame_can_be_retried_with_a_smaller_demand` 断言了「拒绝后同 tick 号可用更小需求通过」。

`handles` 是帧前快照，不是帧后实测上界：一帧内新产生的句柄只有「本帧提交并立刻释放的 payload」。要收得更紧需要在驱动内部挂钩，属于引擎改动，本层不做，这里如实记录。

## 确定性

`SessionFrameReport`、`SessionOpenReport`、`SessionCloseReport`、`SessionDeferrals` 全是 `Eq + PartialEq`，且不含 `HashMap`、时间、随机数或指针：demanded 先去重排序（`BTreeSet`），mounts 是 `BTreeMap`，HLOD 队列按 `(cluster, level)` 稳定序。所以「同一脚本两遍逐字段相同」可以写成两条 `assert_eq!`，`two_runs_produce_the_same_report_chain` 就是这么做的（两份报告链 + 两份 close 报告全等）。

## 证据（18 条，`text/unit/session_*.rs`）

| 文件 | 断言 |
| --- | --- |
| `session_lifecycle.rs` | `open_three_frames_close_leaves_the_host_empty`：3 挂载 → 3 帧（committed 2/3/1、`payload_bytes == 2 × PAYLOAD`、`io.is_balanced()`）→ close（3 卸载、`live_cells == 0`、`is_clean`）；`close_is_idempotent_and_freezes_the_session`：二次 close 等值、close 后 tick 得 `Closed` 且状态不变；`two_runs_produce_the_same_report_chain`：两遍全等且 HLOD 真装过 level（`loads > 0`、close 释放 2 级） |
| `session_budgets.rs` | `cell_budget_is_exact_and_fails_closed`、`byte_budget_...`、`hlod_request_budget_...`、`handle_budget_...`：每项「恰好等于」通过、「减一」被拒且 `frames/reports/live_cells/retained/hlod_resident` 全冻结；`a_denied_frame_can_be_retried_with_a_smaller_demand` |
| `session_errors.rs` | `an_io_submit_failure_is_a_deferral_of_the_io_subsystem`（`cause == Provider`、分桶进 `deferrals.io`）、`a_provider_that_refuses_the_initial_load_is_a_host_fault_at_open`（`Host{Open,Provider}` + 回滚到 0 个 cell）、`a_provider_that_refuses_a_reload_is_a_host_fault_at_tick`（`Host{Tick,Provider}`、报告入链、可继续、deferred payload 保留）、`hlod_assets_unknown_to_the_proxy_are_a_hlod_fault_at_open`（`Hlod{Open,Provider}` + 回滚）、`an_hlod_asset_missing_at_a_frame_is_recorded_in_the_frame_report`（`loads == 0`、`failures[0].key == (1,1)` 且是 `Read`、显示级留 0、帧仍提交了 cell）、`a_missing_mount_template_is_a_template_fault_at_open`（`Template{Unresolved}`）、`a_resolved_mount_template_is_counted_and_the_mount_still_streams`、`lifecycle_misuse_is_a_continuable_session_error`（`NotMounted`/`ClockRegression`/`DuplicateMount`）、`clusters_with_a_disabled_hlod_section_are_refused_at_open`（`Hlod{Disabled}`） |
| `session_fixture.rs` | 共享夹具（`mod session_fixture` 只在 `lib.rs` 里声明一次，三个测试文件 `use crate::session_fixture::*`），`#![allow(dead_code)]` |

## 未完成与边界

- **驱动不做首装**：会话的 `open` 承担首装，`tick` 只做刷新。要支持「帧内首装」得改驱动相位 ④，那是引擎语义改动，不在本层。
- **HLOD 两帧管线**：帧 N 准入并装载 level，帧 N+1 才切换显示级。压到一帧内需要 section 支持「同帧 complete + 重排」，引擎当前不允许。
- **模板只解析不实例化**：`SessionTemplates` 用 `with_scene_template_body` 校验可路由并记录 `schema/entities/column_bytes`（`SessionTemplateFacts`），不把模板内容注入 cell —— 那是 `cell_plan`/实例化管线的职责。
- **`handles` 预算的帧前语义**见上。
- **`HlodHostError` 的细化**：`HlodProviderError::Read(Missing)` 归到 `SessionHlodFault::Provider`，没有单独的 `UnknownAsset`（内存 reader 的缺失是读失败而非 `UnknownAsset`）；`UnknownAsset` 只在代理确实返回该变体时出现。
