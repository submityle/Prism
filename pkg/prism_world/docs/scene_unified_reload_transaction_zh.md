# prism_world 场景统一重载事务（cell + 嵌套树）设计

- 版本：v0.2（树退休点对齐 cell ownership 发布点）
- 适用引擎：Prism（脱离 Bevy 后的独立引擎，`edition 2024`，`no_std + alloc`）
- 状态：**SHIPPED**（实现 + 14 项专项测试 + 既有回归通过；见 §7 验证）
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

## 2. 公开 API

| 项 | 语义 |
|---|---|
| `SceneTreeKey { template: StableGuid, id: u64 }` | 树在 ledger 内的稳定身份，`Ord` 按 `(template, id)` 升序 |
| `SceneTreeLedger` | 树的权威所有权账本：`trees`、`by_template` 反向索引、`pending_invalidations`、`next_id` |
| `SceneTreeLedger::register/unregister/despawn/get/root/keys/ids_for/len` | 登记与查询（`despawn` 负责 ECS teardown 并移交所有权） |
| `SceneTreeLedger::admit_invalidations/pending_invalidations` | 记录并读出待重载模板闭包 |
| `SceneTreeLedger::candidates/candidates_for/validate` | 由闭包求候选（按 key 升序）、或在 staging 前排序 + 校验 |
| `SceneEcsHost::reload_cells_and_trees_atomic` | 总事务入口（cell 批次 + 候选树批次 + 可选持久化日志） |
| `SceneEcsHost::reload_pending_cells_and_trees_atomic` | 便捷入口：候选由 ledger 的 pending invalidation 闭包派生 |
| `SceneReloadOutcome { cells, trees, persistence_snapshot }` | 实际提交顺序 + 使用的持久化快照序号 |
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
3. **tree staging（加性，不退休）**：把候选句柄从 ledger 移出，逐棵调用
   `prism_scene::stage_nested_replacement`，得到 `Vec<NestedTreeStage>` 并连同旧树句柄一起
   收进 `StagedTreeBatch`。每一步都是**加性**的：新树在旁边长全并存活，旧树一个实体都不动，
   跨候选共享 `NestedSpawnLimits::max_instances` 预算。失败时逆序 `NestedTreeStage::discard`
   **逐棵**回收已完成的暂存树（不泄漏），按原序把全部旧树重新登记进 ledger，丢弃 cell 批次的
   staged replacement，保留 pending，返回 `Candidate`。
4. **发布（先 cell，后树）**：先 `publish_staged_cell_batch` 一次性切换 cell ownership
   （含 retired 队列与持久化对象表），再 `StagedTreeBatch::publish` 逐棵
   `NestedTreeStage::commit` 安装新树并退休旧树，最后清 pending 闭包。两步都不可失败。
   顺序固定为「cell 先、树后」，理由见 §6.1。

失败点的对称性由此成立：阶段 1–3 的任何失败都在发布之前返回，世界只剩「全部旧的」且
`World::entity_count()` 不变；发布之后不再有任何 `Result`，因此不存在「一半新一半旧」。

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

## 7. 验证（真实执行）

```
CARGO_TARGET_DIR=/private/tmp/prism-t-swap CARGO_PROFILE_DEV_DEBUG=0 \
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
cargo test -p prism_world --features scene_host --offline
```
- `scene_transaction` target：14 passed / 0 failed（既有 10 项 + 新增 4 项证据全部保留并通过）。
- `--lib`：52 passed / 0 failed；`streaming_tick` target：16 passed / 0 failed。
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

不变量：`reload_cells_atomic` / `reload_cells_atomic_with_persistence` 行为不变；
`SceneReloadError` / `SceneReloadOutcome` / `SceneTreeKey` / `SceneTreeStageError` 形状不变；
`reload_cells_and_trees_atomic` 与 `reload_pending_cells_and_trees_atomic` 的签名不变
（`pkg/prism_world_runtime` 与 `streaming_tick.rs` 的调用点因此零改动）。

## 9. 多维质量评估（§12）

| 维度 | 结论 | 依据 |
|---|---|---|
| 性能 | 满足 | 稳态热路径只有一次 `BTreeMap` 插入与一次 ownership swap；排序 O(n log n) 且 n = 单批 cell/树数量；无额外分配热点、无锁、无 panic 路径、无 `unsafe` |
| 效果 | 满足 | 14 个用例（10 既有 + 4 证据）覆盖四个要求失败点与「旧树在 staging 中存活」；`entity_count` 强断言排除半提交；成功用例断言两侧同代际；`abandoned_nested_stage_leaks()` 增量断言排除暂存树泄漏 |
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
