# prism_world 场景统一重载事务（cell + 嵌套树）设计

- 版本：v0.3（稳定实体原地更新接入统一重载事务）
- 适用引擎：Prism（脱离 Bevy 后的独立引擎，`edition 2024`，`no_std + alloc`）
- 状态：**SHIPPED**（实现 + 21 项专项测试 + 既有回归通过；见 §7 验证）
- 关联：`docs/prism_scene_design_zh.md` §27 live reload 接缝、`docs/prism_world_system_implementation_zh.md`
- 回链模块：`pkg/prism_world/src/scene_transaction.rs`、`pkg/prism_world/src/scene_host.rs`、
  `pkg/prism_world/text/unit/scene_transaction.rs`

## 1. 缺口与目标

`prism_scene_design_zh.md` §27 明确记录：`SceneEcsHost::reload_cells_atomic[_with_persistence]`
只拥有 world cell，`NestedSceneTreeRegistry::reload_invalidated_nested_trees` 只拥有依赖树，
二者「未与 world cell ownership batch 合成为总事务」。一次模板变更通常同时失效两侧，
于是存在一个可观测的坏状态：**新 cell 已发布而树仍是旧的**（或反之），一帧里的 cell 与
嵌套树来自两个不同内容代际，运行时绑定/持久化对象映射因此可能指向已被退役的实体。

本设计的目标是让两侧共享**唯一一个提交点**，并让提交点的**内部顺序**也不产生坏中间态：

- 任一阶段失败，不改变任何已发布状态，且返还全部旧 cell / 旧树 / 旧 pending invalidation；
- 提交阶段依次切换 cell ownership、tree ownership、`GUID → tree IDs` 反向索引与
  pending invalidation：**先发布 cell ownership，再退休旧树**，因此任何可观察到的中间态都是
  「新 cell + 旧树（仍可解析）」，而不是「旧树已死 + 旧 cell」；
- 树侧的 staging 是**加性**的（`prism_scene` stage-only 原语）：旧树在 staging 全过程中
  始终存活，退休只发生在发布阶段；
- 持久化路径两侧共用同一个 `AppendOnlyLog` 快照，两侧持久化记录属于同一批。

v0.3 追加一个目标，它把「模板演进」与「实体身份」解耦：

- **能原地更新时优先原地更新**：布局兼容的树模板演进不再无条件作废旧 `Entity`。候选树的
  `UpdateRequest` 若不声明 `Rebuild`，走 `prism_scene::entity_update` 的原地路径（解析每个 slot、
  校验布局、产出 `ComponentWrite`），实体身份、`World::entity_count()` 与 ledger 中的树句柄
  全部保持不变；只有显式声明 `Rebuild` 或原地准备被拒时，才回到既有 stage/commit 路径。
  原地路径的 slot 数计入新的 `InPlaceUpdateBudget`，超限 fail-closed 且世界零改动。

## 2. 公开 API

| 项 | 语义 |
|---|---|
| `SceneTreeKey { template: StableGuid, id: u64 }` | 树在 ledger 内的稳定身份，`Ord` 按 `(template, id)` 升序 |
| `SceneTreeLedger` | 树的权威所有权账本：`trees`、`by_template` 反向索引、`pending_invalidations`、`next_id` |
| `SceneTreeLedger::register/unregister/despawn/get/root/keys/ids_for/len` | 登记与查询（`despawn` 负责 ECS teardown 并移交所有权） |
| `SceneTreeLedger::admit_invalidations/pending_invalidations` | 记录并读出待重载模板闭包 |
| `SceneTreeLedger::candidates/candidates_for/validate` | 由闭包求候选（按 key 升序）、或在 staging 前排序 + 校验 |
| `SceneEcsHost::reload_cells_and_trees_atomic` | 总事务入口（cell 批次 + 候选树批次 + 可选持久化日志） |
| `SceneEcsHost::reload_pending_cells_and_trees_atomic` | 便捷入口（既有语义不变）：候选由 ledger 的 pending invalidation 闭包派生，全部走 stage/commit |
| `SceneEcsHost::reload_cells_and_trees_with_updates_atomic` | 原地优先的总事务入口：多一个 `SceneTreeUpdates` 参数；两个既有入口都以 `SceneTreeUpdates::without_in_place()` 委托给它，因此三条入口共用同一实现、同一提交点 |
| `SceneTreeUpdates` | 一次事务的「逐树更新请求 + 原地预算」：`new(budget)`/`without_in_place()`/`with(key, request)`/`len`/`is_empty`/`budget`/`get`；不声明任何请求即等价于纯 stage/commit |
| `InPlaceUpdateBudget { max_trees, max_slots }` | 原地路径独立预算：`new`/`none`（= `Default`）/`max_trees`/`max_slots`；在**任何 staging 之前**校验，超限返回 `InPlaceBudget` 且世界零改动 |
| `InPlaceBudgetExceeded { budget, trees, slots }` | 超限明细：预算本身 + 本次请求的树数/slot 数，便于调用方按差值调参 |
| `InPlaceUpdateFailure { Refused, Rebuild, Invariant }` | 原地失败三臂，均带失败的 `SceneTreeKey`：`Refused`（准备期被拒，世界未改）、`Rebuild`（准备期 stage 重建失败）、`Invariant`（落地期布局不变量，见 §6.6） |
| `SceneTreeReloadClass { InPlace, Migrated, Rebuilt }` | 单棵树的实际类别；`preserves_identity()` 精确表达「`Entity` 身份是否被保留」（`InPlace`/`Migrated` 保留，`Rebuilt` 换代） |
| `SceneTreeReloadDetail { key, class, root, preserved, instances, in_place_slots, migrated_slots }` | 逐树明细：`root` 是重载后该树的根实体，`preserved` 是被保留身份的具体 `Entity` 列表，`instances` 是该树实例数 |
| `SceneReloadOutcome { cells, trees, persistence_snapshot, in_place, migrated, rebuilt, tree_details }` | 提交顺序 + 快照序号 + **三类计数** + 逐树明细；`trees` 语义收紧为「**换代**的树」（原地树不在其中），`detail(key)`/`preserved_entities()`/`kept_every_identity()` 提供查询 |
| `StagedTreeBatch` | 已 staging、未发布的树批次：持有每棵候选的 `NestedTreeStage` 与旧树句柄，**尚未退休任何旧树** |
| `StagedTreeBatch::len/is_empty/keys/staged_root` | 批次查询；`staged_root(key)` 暴露「发布前已存活的新树根」，这是加性窗口无害的证明点 |
| `StagedTreeBatch::publish(self, &mut World, &mut SceneTreeLedger)` | 明确的**发布**阶段：按 key 升序逐棵 `NestedTreeStage::commit`（安装新树 + 退休旧树），最后清 pending 闭包；不可失败 |
| `StagedTreeBatch::discard(self, &mut World, &mut SceneTreeLedger)` | 明确的**丢弃**阶段：逆序逐棵 `NestedTreeStage::discard` 回收暂存树，旧树句柄按原序重登记；不可失败 |

`SceneReloadError<E>` 只有两个分支：`Cell(SceneEcsHostError<E>)` 与 `Tree(SceneTreeStageError)`；
`SceneTreeStageError` 区分 `TreeNotRegistered` / `DuplicateTree` / `TreeAnchorMissing` /
`TreeTemplateMismatch` / `Candidate(SceneTreeReloadFailure { cause, candidates })`。

## 3. 事务阶段

1. **校验（无副作用）**：候选排序去重；每个候选必须已登记、root anchor 存活、
   `SceneInstance::template` 与 key 一致。失败点 (d) 落在这里，此时 cell 侧尚未 staging。
2. **cell staging**：`stage_cell_batch` 按 sector 稳定排序后逐个构造 replacement；
   持久化路径先`Timeline::replay` 一次得到唯一快照序号，再对每个 sector
   `restore_cell_persistence`，随后 provider typed replay。任一 sector 失败 → 逆序 despawn
   已 staged replacement 并返回。
   校验阶段还包含两项 v0.3 前置检查：`updates` 里出现的每个 key 必须是**本次候选**
   （否则 `UpdateTreeNotSelected`），且 `InPlaceUpdateBudget` 必须容得下将要原地更新的
   树数与 slot 数（否则 `InPlaceBudget`）。两者都发生在任何 staging 之前。
3. **tree staging（加性，不退休；只针对要换代的候选）**：把**声明了 `Rebuild` 或没有请求**的
   候选句柄从 ledger 移出，逐棵调用 `prism_scene::stage_nested_replacement`，得到
   `Vec<NestedTreeStage>` 并连同旧树句柄一起收进 `StagedTreeBatch`。每一步都是**加性**的：
   新树在旁边长全并存活，旧树一个实体都不动，跨候选共享 `NestedSpawnLimits::max_instances`
   预算。失败时逆序 `NestedTreeStage::discard` **逐棵**回收已完成的暂存树（不泄漏），按原序把
   全部旧树重新登记进 ledger，丢弃 cell 批次的 staged replacement，保留 pending，返回
   `Candidate`。
4. **in-place prepare（零写入，唯一可失败的原地阶段）**：把**纯更新**候选的句柄从 ledger 移出，
   逐棵调用 `prism_scene::entity_update::prepare_scene_tree`：解析每个候选 path 对应的 slot、
   把声明的 `SlotLayout` 与实存 archetype 对齐、执行调用方的迁移函数、把结果物化为类型擦除的
   `ComponentWrite`，**一个列都不写**。按 `SceneTreeKey` 升序逐棵准备，任何一棵被拒
   （`Refused`/`Rebuild`/`Invariant`）→ 逆序 `PreparedSceneTree::discard` 丢弃**全部**已准备好的
   计划（含已 staged 的重建代），旧树按原 key 重新登记，返回 `InPlace`。因此「先准备好的兄弟
   树」不会留下任何已改写的列——这正是本阶段存在的理由。
5. **in-place apply（不可失败）**：`apply_prepared_scene_tree` 把准备好的写落盘，并把更新后的树
   重新登记回原 key（`Entity` 身份与根句柄不变）。阶段 4 已证明每个 slot 的实存集合与新模板
   声明一致，而阶段 4→5 之间事务独占 `&mut World` 且不调用任何 provider，因此这一阶段不可能
   返回错误（残留的 `LayoutNotApplied` 需要实存集合在两步之间被改动，见 §6.6）。
6. **发布（先 cell，后树）**：先 `publish_staged_cell_batch` 一次性切换 cell ownership
   （含 retired 队列与持久化对象表），再 `StagedTreeBatch::publish` 逐棵
   `NestedTreeStage::commit` 安装新树并退休旧树，最后清 pending 闭包；原地更新过的模板同样
   不再 pending（`SceneTreeLedger::settle_invalidations`，否则同一个失效闭包会被反复重放）。
   两步都不可失败。顺序固定为「cell 先、树后」，理由见 §6.1。

失败点的对称性由此成立：阶段 1–5 的任何失败都在发布之前返回，世界只剩「全部旧的」且
`World::entity_count()` 不变；阶段 4 零写入、阶段 5 不可失败，因此**没有任何失败路径会留下
已改写的列**；发布之后不再有任何 `Result`，因此不存在「一半新一半旧」。

### 3.1 发布顺序的最终选择与理由（v0.3 决策点）

原地写列**无法回滚**（`World` 不实现 `Clone`，也没有可整体回滚的快照入口；`WorldSnapshot`
只覆盖显式登记的组件且无法还原「写入前的位模式」）。因此要把原地更新接进「单点、不可失败、
失败零改动」的事务，只有两条自洽的路：

- **方案 B：排在 cell 发布之后**。发布先完成，原地写列落在「已不可失败」的区域里。代价是
  提交点之后仍留着一个可失败步骤：若某个 slot 的实存集合在准备与落地之间变化，就只能要么
  返回错误（世界已发布却报错），要么静默偏离调用方声明的版本。二者都违反「提交点不可失败」。
- **方案 A（最终选择）：先准备、再落地、最后发布**。把**全部**可失败工作（校验、cell staging、
  树的加性 staging、原地准备）压到发布之前，让唯一写列的阶段成为「已被证明不可能被拒」的阶段，
  于是错误路径保持零改动、提交点保持不可失败。

选择 A 的代价是一个有界的观察窗口：阶段 5 到阶段 6 之间，外部若能看到世界，会看到「旧 cell +
已推进到新模板值的树」。这不是代际错配：树没有换代、没有任何旧实体被释放，只是同一批实体的
列值前进了；反向顺序（方案 B）暴露的是镜像窗口（新 cell + 旧值），却把提交点变成可失败的。
而且这个窗口在实现上不可观测：事务从阶段 4 到阶段 6 独占 `&mut World`，期间不调用任何能重入
世界的 provider 回调（原地路径不 staging 任何重建代，`stage.commit` 只发生在阶段 6）。

**被否决的第三条路**：把两类候选拆成两个事务串行提交。它会把「重建后的树」与「另一代模板下的
原地树」同时留在一个世界里，正好是本模块存在要消除的错配，因此不接受。

## 4. 顺序与确定性

- cell 顺序：`SectorId` 升序（`SectorId: Ord`），与调用方入参顺序无关；重复 sector 在校验期
  以 `DuplicateReloadSector` 拒绝。
- tree 顺序：`SceneTreeKey` 升序，即先 `StableGuid` 后 ledger id；候选来源是
  `BTreeMap`/`BTreeSet`，不存在 `HashMap` 迭代序依赖。
- 失败点确定：两侧都在排序后的序列上顺序执行，第一个失败点由「排序后序号」唯一确定，
  与入参顺序无关。测试 `unified_reload_commit_order_is_deterministic` 与
  `unified_reload_failure_point_is_deterministic` 用正序/逆序两次运行比较返回值
  （提交顺序、错误值完全相同）。

## 5. 失败原子性覆盖

| 注入点 | 测试 | 断言 |
|---|---|---|
| (a) 第 N 个 cell staging 失败 | `cell_staging_failure_leaves_cells_and_trees_intact` | 旧 cell root 不变且存活、旧树不变且存活、pending 保留、`entity_count` 不变、`stage_attempts == 2` |
| (b) 树候选 spawn 失败（同批已 staging 兄弟） | `tree_candidate_failure_restores_every_old_tree` | `cause == Provider(Unavailable)`、失败候选列表按 key 升序、全部旧树按原 key 恢复、pending 保留、`entity_count` 不变 |
| (c) 持久化 replay 失败 | `persistence_replay_failure_keeps_cells_trees_and_pending` | 旧 cell/树全部留守、`replay_calls == 1`、日志长度不变 |
| (d) 提交前校验失败（tree root anchor 缺失） | `missing_tree_anchor_is_rejected_before_staging` | `TreeAnchorMissing`、`stage_attempts == 0`（cell 未被触碰）、ledger 不变、pending 保留 |
| 重复候选 | `duplicate_tree_candidates_are_rejected_before_staging` | `DuplicateTree`、`stage_attempts == 0` |
| 成功提交 | `unified_reload_commits_cells_and_trees_together` | 两侧同时换代、旧实体全部回收、ledger 长度不变、pending 清空、`entity_count` 前后相等 |
| 持久化同批 | `unified_reload_with_persistence_replays_one_snapshot_for_both_sides` | `persistence_snapshot == Some(1)`、两个 cell 都 replay 到同值 55、树 override 也 replay、日志长度仍为 1 |
| 便捷入口 | `pending_reload_entry_point_drives_the_same_transaction` | 只有命中闭包的树被重载，未命中的树原样保留，pending 清空 |
| **证据①：staging 中旧树全存活** | `previous_trees_stay_resolvable_inside_the_provider_callback` | 在 `replay_instance_overrides`（生产中等价于能重入 `World` 的 despawn 钩子）内观察：3 次回调中 6/6 旧树实体存活、staged root 已存活、`entity_count ∈ (before, before+8]`（新增的只有 2 个 staged cell + 6 个 staged 树实体） |
| **证据②：发布后换代正确** | `publication_retires_previous_trees_after_cells_take_ownership` | 旧树 6 个实体全部消失；新根可解析（`SceneInstance::template` 匹配、provider override 已重放为 `TreeMarker(2)`）；cell 全是新 root；ledger 长度不变、pending 清空、`entity_count` 前后相等 |
| **证据③：发布前失败两例** | `failure_before_cell_publication_keeps_every_previous_tree` | ①tree staging 失败（先成功 staged 兄弟再失败）：`cause == Provider(Unavailable)`、候选列表按 key 升序、旧树全存活并按原 key 恢复、pending 保留、`entity_count` 不变；②cell staging 失败：`observed` 为空（树侧一棵都没 stage）、旧树全存活、pending 保留、`entity_count` 不变 |
| **证据④：无暂存树泄漏** | `no_path_abandons_a_staged_generation` | 成功路径连跑 3 轮 + tree staging 失败路径 1 轮，`abandoned_nested_stage_leaks()` 增量恒为 `(0, 0)`，`entity_count` 每轮都不变 |
| **证据⑤：原地优先，身份保留** | `in_place_update_keeps_entity_identity_across_template_evolution` | 布局兼容的模板演进后：旧 `Entity` 仍能取到组件且值为新值（`TreeMarker == 9`）、`ledger.root(key)` 仍是旧根、树的 4 个旧实体全部存活、`entity_count` 不变、`abandoned_nested_stage_leaks()` 增量 `(0, 0)`、`outcome.in_place == 1` 且 `rebuilt == 0`、`outcome.trees` 为空、`detail.class == InPlace` 且 `preserved.len() == 2`、pending 被结算 |
| **证据⑥：必须重建时仍走既有阶段（同批混合）** | `rebuild_candidate_keeps_the_stage_commit_path_in_a_mixed_batch` | 同一批里一棵原地、一棵显式 `Rebuild`：`outcome.trees == [key_three]`（只有重建树换代）、计数 `(in_place, migrated, rebuilt) == (1, 0, 1)`、原地树旧实体全存活且根不变、重建树旧实体全部回收且 `detail.preserved` 为空、`entity_count` 不变、泄漏增量 `(0, 0)` |
| **证据⑦：原地准备被拒 → 已准备的兄弟树一列未改** | `refused_in_place_candidate_writes_no_column_of_a_prepared_sibling` | 按 key 升序先准备树 1、再由树 3 的迁移函数拒绝：`InPlaceUpdateFailure::Refused { key: key_three }`、两棵树全部列的 `(entity, 存活, 值)` 快照与失败前逐位相等、`entity_count` 不变、ledger 两棵根不变、pending 保留 |
| **证据⑧：cell staging 失败 → 原地零落盘** | `cell_staging_failure_lands_no_in_place_write` | `Cell(Provider(()))`、列快照逐位相等、ledger 根不变、pending 保留、泄漏增量 `(0, 0)` |
| **证据⑨：tree staging 失败 → 原地零落盘** | `tree_staging_failure_lands_no_in_place_write` | 混合批里重建候选 staging 失败：`Candidate(_)`、原地候选列快照逐位相等、`entity_count` 不变、ledger 两棵都在、pending 保留、泄漏增量 `(0, 0)` |
| **证据⑩：原地预算 fail-closed** | `in_place_budget_fails_closed_before_any_staging` | 声明 2 slot 的请求遇 `max_slots = 1` → `InPlaceBudget{trees: 1, slots: 2}` 且 `stage_attempts == 0`（连 cell 都没 staging）；遇 `max_trees = 0` → `InPlaceBudget{trees: 1, slots: 2}`；两次都列快照逐位相等、`entity_count` 不变、ledger 与 pending 不变 |
| **证据⑪：更新必须点到候选** | `update_for_a_tree_outside_the_candidate_list_is_rejected` | 给未列入本次候选的树发请求 → `UpdateTreeNotSelected(key_three)`、`stage_attempts == 0`、世界与 pending 不变 |

「无半提交」用 `World::entity_count` 强断言：替换体若被提前发布或被提前回收，计数必然改变。

## 6. 已知边界与取舍

1. **「旧树已死、新 cell 未发布」窗口已消除**（`prism_scene` stage-only 原语落地：commit
   `4fc63ff961` 提供 `stage_nested_tree` / `stage_nested_replacement` + `NestedTreeStage`）。
   发布顺序固定为「先 cell ownership、再退休旧树」，因此**唯一**可观察的中间态是
   「新 cell + 旧树（仍可解析）」。这个方向的取舍不是对称的：释放实体是整个事务里唯一不可逆的
   一步，若先退休旧树，中间态会变成「旧 cell + 死树」——已发布的 cell ownership 仍然指向
   已被释放的实体，是真实的悬垂引用；而反过来「新 cell + 旧树」只是多存活一代（旧树仍可被
   解析、仍可被 despawn），不会产生悬垂。故把不可逆步骤放在最后。
   **剩余边界**：`NestedTreeStage::commit` 把「安装新树」与「退休旧树」融合为一个调用，且它是
   唯一交出 staged `SceneTreeSpawn` 的公开入口，因此树侧无法像 cell 侧那样拆成两个可观察步骤。
   `StagedTreeBatch::publish` 逐棵发布，对单棵树而言「新树已存活」先于「该树旧代死亡」，任意时刻
   每棵树都至少有一代可解析；但 despawn 钩子仍能看到某一代旧树正在退出，这与任何单代 teardown
   的暴露面相同。要彻底把树侧也拆成两步，需要在 `prism_scene` 再暴露「交出 staged 句柄但不退休」
   的第三态，属于后续可选优化。
2. **不提供两阶段提交 + 幂等重试**：本事务在单进程内独占 `&mut World`，两侧不持有不同锁、
   provider 回调也不能重入（回调用的是同一 `&mut World`），因此同一临界区合成是可行的，
   不需要跨进程 2PC。若将来把两侧拆到不同执行器（e.g. 异步 IO 线程），再引入 2PC。
3. **不可回滚域**：provider 在 staging 中途留下的外部副作用、ECS observer 副作用、外部资源
   句柄不属于回滚域——与 `reload_cells_atomic` 既有契约一致，provider 必须自行清理。
4. **pending invalidation 只在提交时清除**：失败路径保留全部 pending，语义是「下次再试」；
   若某个失效模板当前没有登记树，它的 pending 会保留到之后注册新树时再消费。
5. **`candidates` 即失效闭包**：事务从候选反推闭包（候选的模板集合），因此调用方传入候选即
   表示「请求重载它」。这样不会出现「闭包命中但漏传候选」或相反的错配；`candidates_for`
   仍保留显式闭包查询能力。
6. **原地路径的残留窗口：`InPlaceUpdateFailure::Invariant`**。落地阶段（§3 阶段 5）写列本身不可
   回滚，它的「不可失败」不是靠回滚，而是靠**前置证明**：阶段 4 已校验每个 slot 的实存组件集合
   与新模板声明一致，而阶段 4→5 之间事务独占 `&mut World`、不调用任何 provider，故实存集合
   不可能变化，`LayoutNotApplied` 在本事务内不可达。若将来策划「准备与落地之间插入可重入调用」，
   这条不变量立即失效，必须重新设计（而不是在此处加回滚）。测试用 `Refused` 覆盖了同样强的事实：
   一棵树在准备期被拒时，**已准备好的兄弟树一列未改**（证据⑦）。
7. **混合批不是「最严格意义」的原子**。阶段 3 staging 重建代、阶段 5 写原地列、阶段 6 发布：
   一次事务里两类树同时推进，但任何失败都发生在发布之前，且失败路径上文已证明不留下已改写列。
   把两类拆成两个事务被明确否决（见 §3.1 末段）：那会把两代模板的树留在同一个世界里。
8. **原地更新不 staging 重建代，因此不受 `NestedSpawnLimits` 约束**，改用独立的
   `InPlaceUpdateBudget`（树数 + slot 数）。两者预算口径不同（实例数 vs slot 数），混用会让
   调用方无法表达「允许重建 8 个实例、但只允许原地改 2 个 slot」这类策略。

## 7. 验证（真实执行）

```
CARGO_TARGET_DIR=/private/tmp/prism-t-inplace CARGO_PROFILE_DEV_DEBUG=0 \
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
cargo test -p prism_world --features scene_host --offline
```
- `scene_transaction` target：**21 passed / 0 failed**（既有 14 项 + v0.3 新增 7 项证据全部通过）。
- `--lib`：52 passed / 0 failed；`streaming_tick` target：23 passed / 0 failed。
- `cargo build -p prism_world_runtime --features streaming_tick --offline`：通过（跨 crate 无破损，
  调用点 `streaming_tick.rs` 无需改动）。
- `cargo clippy -p prism_world --features scene_host --all-targets --no-deps -- -D warnings`：
  本次改动的两个文件零告警；该 crate 仍有既有告警（`lib.rs` test 模块的
  `unnecessary qualification`、`scene_host.rs` 的 `collapsible_if`、
  `persistence_bridge.rs` 的 `items after a test module`、`regression_tests.rs` 的
  `field_reassign_with_default`、`benches/world_tick.rs` 的 `undocumented_unsafe_impl`），
  均不在本次写集内、未修改。
- `cargo fmt -p prism_world -- --check`：通过。

注：`prism_world` 只有 `scene_host` / `simulation` 两个 feature，没有 `scene_templates`
（该 feature 属 `prism_world_runtime`），因此命令使用 `--features scene_host`。

## 8. 与既有 API 的关系

**有破坏性变更**（引擎未发布，v0.1.0 内就地调整）：

| 变更 | 旧 | 新 |
|---|---|---|
| 树批次提交 | `StagedTreeBatch::commit(self, &mut SceneTreeLedger)` | `publish(self, &mut World, &mut SceneTreeLedger) -> Vec<SceneTreeKey>` |
| 树批次丢弃 | 无（只能靠 drop，会泄漏暂存实体） | `discard(self, &mut World, &mut SceneTreeLedger) -> usize` |
| 树批次观测 | 无 | `staged_root(self, SceneTreeKey) -> Option<Entity>` |
| `SceneTreeLedger::stage_trees` | 结束时已退休旧树 | 返回持有 `NestedTreeStage` 的批次，**不退休任何旧树** |
| 发布顺序 | 树先、cell 后 | **cell 先、树后** |
| `StagedTreeBatch` 生命周期 | 无 `must_use` 提示 | `#[must_use = "…dropping it leaks every staged generation"]` |
| 原地/迁移/重建 计数 | `SceneReloadOutcome { cells, trees, persistence_snapshot }` | 追加 `in_place`/`migrated`/`rebuilt`/`tree_details`，`trees` 收紧为「换代的树」，并新增 `detail`/`preserved_entities`/`kept_every_identity` |
| 原地更新入口 | 无（`prism_scene::update_scene_tree` 只能单棵树、且自带提交） | `SceneEcsHost::reload_cells_and_trees_with_updates_atomic` + `SceneTreeUpdates` + `InPlaceUpdateBudget` |
| 原地更新的准备/落地拆分 | `prism_scene::update_scene_tree` 一步完成准备与落地 | 追加 `prepare_scene_tree` / `apply_prepared_scene_tree` / `PreparedSceneTree`（`update_scene_tree` 改为二者的组合，行为不变），这是 `prism_world` 能在发布前「零写入地验证、再统一落地」的前提 |
| pending 结算 | 只由 `StagedTreeBatch::publish` 清掉换代的模板 | 增加 `settle_invalidations`：原地更新的模板同样不再 pending，否则同一失效闭包会被反复重放 |

不变量：`reload_cells_atomic` / `reload_cells_atomic_with_persistence` 行为不变；
`SceneReloadError` / `SceneTreeKey` 形状不变；`SceneReloadOutcome` **只增字段不删字段**；
`SceneTreeStageError` 只增变体（`UpdateTreeNotSelected`/`InPlaceBudget`/`InPlace`）；
`reload_cells_and_trees_atomic` 与 `reload_pending_cells_and_trees_atomic` 的签名不变
（`pkg/prism_world_runtime` 与 `streaming_tick.rs` 的调用点因此零改动），二者现在都委托给
`reload_cells_and_trees_with_updates_atomic` 并以 `SceneTreeUpdates::without_in_place()`
表达「本批不做原地更新」，因此**不提供请求时行为与 v0.2 完全一致**。
`prism_scene::entity_update::update_scene_tree` 的签名与语义不变（205 项 `prism_scene` 测试全绿）。

## 9. 多维质量评估（§12）

| 维度 | 结论 | 依据 |
|---|---|---|
| 性能 | 满足 | 稳态热路径只有一次 `BTreeMap` 插入与一次 ownership swap；排序 O(n log n) 且 n = 单批 cell/树数量；无额外分配热点、无锁、无 panic 路径、无 `unsafe` |
| 效果 | 满足 | 21 个用例（14 既有 + 7 v0.3 证据）覆盖四个要求失败点、「旧树在 staging 中存活」与原地四条证据（身份保留 / 混合批两类互不干扰 / 三种失败零改动含「已准备的兄弟树一列未改」/ 预算 fail-closed）；`entity_count` 强断言排除半提交；成功用例断言两侧同代际与三类计数；`abandoned_nested_stage_leaks()` 增量断言排除暂存树泄漏 |
| 易用性 | 部分 | 总入口 + 便捷入口两档，错误类型只分两臂，`SceneReloadOutcome` 直接给出提交顺序；代价是调用方需自建 `SceneTreeLedger` 并保持其与 `prism_scene` 树句柄同源（不可绕过 ledger 私自 despawn） |
| 易维护性 | 满足 | cell 侧 staging/publish/discard 三段收敛为单一实现，两个既有入口与新入口共用，逻辑不再重复；`no_std`、无 `unsafe`、注释讲 why |
| 易拓展性 | 满足 | 新增树批次/持久化模式只需扩 `SceneTreeLedger` 与 `SceneReloadOutcome`；§6.1 的「旧树已死、新 cell 未发布」窗口已由 `prism_scene` stage-only 原语（commit `4fc63ff961`）消除，剩余边界只剩每棵树内部「安装 + 退休」不可再拆 |
| 易迭代性 | 满足 | 纯新增 API，既有入口零改动语义；设计文档 + 主文档各追加一段，可按 feature/版本继续演进 |
| 健壮性 | 满足 | 所有失败路径 `Result` 返回、无静默吞错；校验前置（重复/未登记/锚点缺失/模板不匹配）先于任何 staging；确定性由排序保证并被测试锁定 |
| 安全 | 满足 | `#![forbid(unsafe_code)]` 全域；无 FFI；持久化字节输入仍走 `prism_world_persist` 既有校验；错误路径不泄漏已 staged 实体（逆序 despawn + 重登记） |

取舍记录：本设计明确偏向**健壮性/效果**（宁可多一次排序与账本搬运、并多付一份 staging 期的
双代实体内存，也要保证单提交点且中间态无悬垂引用），牺牲的是 staging 期间新旧两代实体同时存活
（内存峰值约多一代树）与调用方需要维护 ledger 的少量易用性；后者有明确后续路径
（`NestedSceneTreeRegistry` 可直接内建 `SceneTreeLedger`）。未覆盖项：跨进程/异步执行器的两阶段提交、
typed component/schema migration、稳定 `Entity` 原地增量更新，均仍属 `PLANNED`。
