# prism_world 场景统一重载事务（cell + 嵌套树）设计

- 版本：v0.1
- 适用引擎：Prism（脱离 Bevy 后的独立引擎，`edition 2024`，`no_std + alloc`）
- 状态：**SHIPPED**（实现 + 10 项专项测试 + 既有回归通过；见 §7 验证）
- 关联：`docs/prism_scene_design_zh.md` §27 live reload 接缝、`docs/prism_world_system_implementation_zh.md`
- 回链模块：`pkg/prism_world/src/scene_transaction.rs`、`pkg/prism_world/src/scene_host.rs`、
  `pkg/prism_world/text/unit/scene_transaction.rs`

## 1. 缺口与目标

`prism_scene_design_zh.md` §27 明确记录：`SceneEcsHost::reload_cells_atomic[_with_persistence]`
只拥有 world cell，`NestedSceneTreeRegistry::reload_invalidated_nested_trees` 只拥有依赖树，
二者「未与 world cell ownership batch 合成为总事务」。一次模板变更通常同时失效两侧，
于是存在一个可观测的坏状态：**新 cell 已发布而树仍是旧的**（或反之），一帧里的 cell 与
嵌套树来自两个不同内容代际，运行时绑定/持久化对象映射因此可能指向已被退役的实体。

本设计的目标是让两侧共享**唯一一个提交点**：

- 任一阶段失败，不改变任何已发布状态，且返还全部旧 cell / 旧树 / 旧 pending invalidation；
- 提交阶段一次性切换 cell ownership、tree ownership、`GUID → tree IDs` 反向索引与
  pending invalidation，提交本身不可失败，因此不存在可见的中间状态；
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
| `StagedTreeBatch` | 已 staging 未提交的树批次，`commit(self, &mut ledger)` 不可失败 |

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
3. **tree staging**：把候选句柄从 ledger 移出，交给
   `prism_scene::reload_invalidated_nested_trees` 做「先完整 staging 全部候选、再退休旧树」；
   失败时按原序把全部旧树重新登记进 ledger 并返回 `Candidate`。cell 侧此时被
   `discard_staged_cell_batch` 丢弃。
4. **提交**：`StagedTreeBatch::commit` 先切换树所有权（树表 → 反向索引 → pending 闭包），
   再 `publish_staged_cell_batch` 一次性切换 cell ownership（含 retired 队列与持久化对象表）。
   两步都不可失败，且顺序固定为「树先、cell 后」，使 cell teardown 钩子看到自洽的树账本。

失败点的对称性由此成立：阶段 1–3 的任何失败都在提交之前返回，世界只剩「全部旧的」；
提交之后不再有任何 `Result`，因此不存在「一半新一半旧」。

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

「无半提交」用 `World::entity_count` 强断言：替换体若被提前发布或被提前回收，计数必然改变。

## 6. 已知边界与取舍

1. **树批次的旧树退休早于 cell 提交**（真实约束，不是实现选择）。`prism_scene` 没有
   「只 staging 不退休」的公开原语（`stage_nested_replacement`/`clone_tree_handle` 均为私有），
   而 `SceneTreeSpawn` 不可 `Clone`，所以 prism_world 无法把「退休」推迟到 cell 提交之后；
   若在 prism_world 内重写 override 匹配逻辑，会复制 `prism_scene` 约 150 行细微逻辑并与其
   演化脱钩。取舍：接受「阶段 3 结束时旧树已退休」这一窗口，代价是**只有**能重入 `World`
   的 ECS despawn 钩子才可能观察到「树已换代、cell ownership 仍是旧的」。通过本 host 观察不到
   该窗口，因为整个事务独占借用 `&mut World`。
   `PLANNED` 替代方案：在 `prism_scene` 增加 `stage_nested_*`（只 staging、返回可提交句柄）
   并把退休拆到总事务的提交阶段，即可彻底消除该窗口。该改动在 `pkg/prism_scene`，本次写集
   之外，故未实施。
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
CARGO_TARGET_DIR=/private/tmp/prism-t-unireload CARGO_PROFILE_DEV_DEBUG=0 \
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
cargo test -p prism_world --features scene_host --offline
```
- 新增 target `scene_transaction`：10 passed / 0 failed。
- `--lib` 既有回归：见 `docs/prism_world_system_implementation_zh.md` 本批条目（数字见该处）。
- `cargo clippy -p prism_world --features scene_host --all-targets --no-deps -- -D warnings`：
  新增/改动文件零告警。
- `cargo fmt -p prism_world -- --check`：通过。

注：`prism_world` 只有 `scene_host` / `simulation` 两个 feature，没有 `scene_templates`
（该 feature 属 `prism_world_runtime`），因此命令使用 `--features scene_host`。

## 8. 与既有 API 的关系

**无破坏性变更**。`reload_cells_atomic` / `reload_cells_atomic_with_persistence` /
`reload_invalidated_nested_trees` 的行为与测试保持原样；本次只是把 cell 侧的
「staging / 发布 / 丢弃」从两个函数里抽成 `pub(crate)` 原语
（`stage_cell_batch` / `publish_staged_cell_batch` / `discard_staged_cell_batch`），
两个既有入口改为调用这些原语，行为等价（含「空批次不做 retired 重试」这一细节）。
新入口是纯新增 API。

## 9. 多维质量评估（§12）

| 维度 | 结论 | 依据 |
|---|---|---|
| 性能 | 满足 | 稳态热路径只有一次 `BTreeMap` 插入与一次 ownership swap；排序 O(n log n) 且 n = 单批 cell/树数量；无额外分配热点、无锁、无 panic 路径、无 `unsafe` |
| 效果 | 满足 | 8 个失败/成功/确定性用例覆盖四个要求失败点；`entity_count` 强断言排除半提交；成功用例断言两侧同代际 |
| 易用性 | 部分 | 总入口 + 便捷入口两档，错误类型只分两臂，`SceneReloadOutcome` 直接给出提交顺序；代价是调用方需自建 `SceneTreeLedger` 并保持其与 `prism_scene` 树句柄同源（不可绕过 ledger 私自 despawn） |
| 易维护性 | 满足 | cell 侧 staging/publish/discard 三段收敛为单一实现，两个既有入口与新入口共用，逻辑不再重复；`no_std`、无 `unsafe`、注释讲 why |
| 易拓展性 | 部分 | 新增树批次/持久化模式只需扩 `SceneTreeLedger` 与 `SceneReloadOutcome`；彻底消除 §6.1 窗口需要在 `prism_scene` 增加 stage-only 原语（已列 PLANNED） |
| 易迭代性 | 满足 | 纯新增 API，既有入口零改动语义；设计文档 + 主文档各追加一段，可按 feature/版本继续演进 |
| 健壮性 | 满足 | 所有失败路径 `Result` 返回、无静默吞错；校验前置（重复/未登记/锚点缺失/模板不匹配）先于任何 staging；确定性由排序保证并被测试锁定 |
| 安全 | 满足 | `#![forbid(unsafe_code)]` 全域；无 FFI；持久化字节输入仍走 `prism_world_persist` 既有校验；错误路径不泄漏已 staged 实体（逆序 despawn + 重登记） |

取舍记录：本设计明确偏向**健壮性/效果**（宁可多一次排序与账本搬运，也要保证单提交点），
牺牲的是树批次恰好提前一步退休旧树的窗口（§6.1）与调用方需要维护 ledger 的少量易用性；
二者都有明确的后续路径（`prism_scene` stage-only 原语；`NestedSceneTreeRegistry` 可直接内建
`SceneTreeLedger`）。未覆盖项：跨进程/异步执行器的两阶段提交、typed component/schema migration、
稳定 `Entity` 原地增量更新，均仍属 `PLANNED`。
