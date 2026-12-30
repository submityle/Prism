# 增量重建（incremental rebuild）设计与验收

本文记录 `prism_asset_build_core` 现有「输入指纹 → 依赖图 → 最小重建集合 → 等价产物」链路的设计
与可执行验收证据。结论先行：**该链路在引擎中已完整实现，本次改动的产出是验收证据与本文档，未改动
`src/` 任何一行**。需要新增能力时请以此文的边界清单为准。

## 1. 输入指纹

指纹由 `src/hash.rs` 的 `derive_artifact_key` 计算，输入为 `ArtifactKeyInputs`：

| 维度 | 字段 | 覆盖的变更 |
|---|---|---|
| 引擎协议 | `protocol_version` | 产物协议升级 |
| 处理器身份 | `processor_id`、`processor_version` | 换处理器、处理器改版本 |
| 依赖产物 | `ordered_inputs: Vec<ArtifactKey>` | 上游产物变化（传递影响的载体） |
| 配方参数 | `canonical_settings` | 规范化后的作业参数 |
| 配置档案 | `profile_hash` | profile 变更 |
| 工具链 | `toolchain_fingerprint` | 编译器/导入器/外部工具版本 |
| 环境 | `environment_fingerprint` | 平台/目标三元组等 |

实现要点：

- 对每个字段做长度前缀编码后做 **域分隔 BLAKE3**（域串 `Prism.AssetBuild.ArtifactKey\0`），
  因此任意字段拼接歧义都不可能撞出同一个 key。
- `ordered_inputs` 已排序，依赖顺序不影响 key。
- 源文件内容不单独建指纹：源内容经 `ImportRecipe`/processor 变成产物字节，产物字节的
  `ContentHash`（CAS 地址）就是它的指纹，`ArtifactDescriptor::content_hash` 同时写进清单。

`src/recipe.rs::plan_with_profile` 把 importer 身份、toolchain、environment、输出契约折叠进每个
作业的 `settings` 指纹（`contract.artifact_key(1, &[])`，profile 位清零），因此「工具版本变了」会
以 `settings` 变化的形式出现在重建计划里，不需要第二套指纹。

## 2. 依赖图与影响传递

- 图：`src/graph.rs::BuildGraph`，`add_job(id, dependencies, processor)`。
- 边方向：产物 → 输入（`job.dependencies()` 是它的输入产物集合）。
- 传递闭包：`DirtySet::from_graph(graph, &changed)` 取直接变更集合的**传递后继闭包**，
  存 `BTreeSet<JobId>`，天然有序去重。
- 可持久化的输入快照：`BuildInputSnapshot{sources, settings, profiles}`（三个 `BTreeMap`），
  规范字节 header `PRISM-BUILD-INPUTS\0\x01`，`from_canonical_bytes` 拒绝任何非规范编码。
- 回答「给定变更集合，最小重建集合是什么」：`BuildInputSnapshot::invalidation_plan(current, graph)
  -> InvalidationPlan`，其结果 `InvalidationPlan{dirty, changes}`（header
  `PRISM-REBUILD-EXPLANATION\0\x01`，`changes` 按 `(JobId, tag)` 排序）既可直接驱动执行，也可
  `CommittedBuildInputs` 落盘后被 `BuildExecutor::load_committed_build_inputs` 读回复查。

## 3. 最小集合的保守性论证

`InvalidationPlan.dirty` 就是「直接变更 ∪ 依赖闭包」，它与真实重建集合的关系：

1. **不下漏**（保守超集）：`src/executor.rs::execute_engine` 在每个作业上用依赖的
   `artifact_keys` 重新派生自己的 key，然后
   `if dirty.contains(id) { 跳过 DDC } else { ddc.get(key) }`。
   未进 dirty 但 key 变化的作业必然 DDC miss → 必然重建。因此
   实际重建集 = `dirty ∪ {key 未命中}` ⊇ 最小重建集。
2. **不多建**（最小性）：key 是全部影响面（§1 七维）的函数，key 相同则字节必然相同（确定性处理器），
   所以非 dirty 且 key 命中的作业可以安全复用。
3. **复用前的校验**：worker 走 `output_limits::verify_cached`，对 CAS 做
   `open_verified(content_hash, byte_len)` 并核对 `reader.byte_len() == descriptor.byte_len`；
   `Corrupt`/`NotFound`/`UnexpectedEof` 一律视为 miss 并重建，**从不信任「清单说它在」**。
   反方向的失配（存储字节与清单指纹不符）由 CAS 自身的 `verify` 在 `put`/`open_verified` 时挡住。

结论：集合是精确闭包，且在执行层被 key 未命中兜底为保守超集——漏重建在机制上不可能发生。

## 4. 原子清单与失败语义

- 每次发布都是 `PublishTransaction`：`stage` 写入新 revision 的 CAS blob（内容寻址，先写
  `.cas-write-*` 临时文件再 rename），全部作业成功后才 `commit_checked`；commit 校验
  `revision == current + 1`。
- 输入记录 `CommittedBuildInputs` 经 `persist_input_record` 落盘：
  `NamedTempFile` → `persist_noclobber` → `sync_all` → `sync_directory`，路径
  `root/revisions/<rev>.inputs-<txid>.bin`；写出前先 `decode` 自校验。
- 因此中途失败后：旧 revision 的清单字节、旧清单引用的每一个 blob 都逐字节不变；新 revision 不存在；
  已写入但未被引用的 blob 只是垃圾（`sweep_unreachable_cas` 可回收），不会进入任何清单。
- 预算 fail-closed：准入发生在**任何处理器与 CAS 变更之前**（`BuildResources` 的 9 个维度），
  产物字节上界与物化输入上界在各自作业内独立拒绝。拒绝时不产生发布、不产生 blob。

## 5. 确定性

- 执行序：`execution_order` 是稳定拓扑序，同层按 `JobId` 排序；`ready` 队列是 `BTreeSet`。
- 副作用序：并行波的产物结果先经 `wave_results::ordered` 按 `JobId` 规范化后才 `ddc.put`/`invalidate`。
- 清单：`Manifest.entries` 是 `BTreeMap<AssetId, _>`，`canonical_bytes()`（header
  `PRISM-MANIFEST\0\x02`，**含 `revision`**）因此与插入顺序、时间戳、调度顺序无关。
- 依赖目录遍历顺序的地方（如 `collect`）都先排序；无时间戳进入任何被比较的字节。

## 6. 可执行证据

文件：`text/integration/incremental_rebuild_evidence.rs`（测试体），`tests/incremental_rebuild_evidence.rs`
为 2 行 `#[path]` 接线（`Cargo.toml` 不在本次写集内，无法声明 `[[test]]`）。7 个用例，全部真实执行：

| 用例 | 断言的不变量 |
|---|---|
| `chain_and_diamond_rebuild_sets_equal_the_dependency_closure` | 链 `1→2→3`（另有独立 4）与菱形 `1→{2,3}→4`（另有独立 5）改根节点时，重建集合**精确等于**闭包 `{1,2,3}` / `{1,2,3,4}`，缓存命中恰为独立节点；第二遍无变更时全部命中 |
| `persisted_build_inputs_answer_the_minimal_rebuild_set` | `execute_explained_with_resources` 只改 job1 的 `settings` 后，`load_committed_build_inputs(rev1)` 读回的 `plan.dirty_set() == [1,2,3]`、`changes().len() == 1`、快照规范字节与输入一致 |
| `incremental_revision_matches_a_full_rebuild_byte_for_byte` | 两个库同一起点：增量 rev1 与冷 DDC 全量 rev1 的 `manifest_bytes` 逐字节相同（580 B）、`artifact_keys` 相同、`entries` 相同、CAS 树逐字节相同（4 个 blob，共 147 B） |
| `changed_fingerprint_and_damaged_storage_both_force_a_rebuild` | 只改 `toolchain_fingerprint`（存储完好）→ 重建；只篡改 CAS blob 字节（清单指纹不变）→ 重建；两者都不复用 |
| `failed_incremental_build_leaves_the_previous_revision_byte_identical` | 根节点指纹变化后下游 job2 注入失败 → 返回错误、`current_revision` 仍是 rev0、rev0 清单字节不变、rev0 引用的每个 blob 字节不变、rev1 不存在 |
| `each_budget_reduced_by_one_fails_closed_without_publishing` | 产物字节上界−1、物化输入上界−1、资源（memory_bytes 9 vs 10）各一例：拒绝且不发布、不落 blob |
| `shuffled_job_insertion_order_produces_identical_bytes` | 作业插入序 `[1,2,3,4,5]` 与 `[1,3,2,5,4]` 两个独立库：清单字节与 CAS 树逐字节相同 |

等价性证据的真实字节数（断言中的常量，实测得出）：rev1 清单 **580 B**；rev1 CAS 树 **4 个 blob /
147 B**（叶子 21 B = `"node-"` 5 B + `u128` id 16 B；中间节点 42 B、63 B；独立节点 21 B）。

### 运行

```bash
CARGO_TARGET_DIR=/private/tmp/prism-t-incb CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 \
  CARGO_BUILD_JOBS=2 cargo test -p prism_asset_build_core --offline --test incremental_rebuild_evidence
```

全量：`cargo test -p prism_asset_build_core --offline` → 38 个测试目标 603 passed / 0 failed
（本次改动前基线 37 目标 596 passed）。

## 7. 边界与未完成项

- **作业数上限**：引擎没有独立的「构建项数」预算维度，项数通过 `BuildResources`（`cpu_threads`
  等 9 维）与 `max_concurrency` 间接约束，且准入在任何写入之前。若需要硬性项数上限，应新增
  `BuildResources` 维度并同步 `fits` 与错误变体，属于新 API 决策，本次未做。
- **跨机器可比性**：`toolchain_fingerprint` / `environment_fingerprint` 由调用方提供，引擎不保证
  两台机器给出相同值；跨机复用依赖调用方把二者算成内容哈希（当前由 `ImportRecipe` 传入）。
- **DDC 淘汰**：`evict_to_capacity` 按容量淘汰缓存条目，淘汰后只是 miss 重建，不影响正确性；
  CAS 侧 `sweep_unreachable_cas` 只删未被任何保留 revision 引用的 blob。
- **同 key 异字节**：若处理器非确定性，第二次重建会得到同 key 不同字节，引擎直接以
  `DdcError::KeyConflict { reason: "key already maps to a different descriptor" }` 失败，而不是
  静默覆盖——这是刻意保留的保护，不要在测试夹具里靠「同 key 改字节」制造失败注入。

## 8. 决策点

1. **测试落点**：本 crate 现有 34 个测试文件都在 `tests/*.rs`，仓库规则要求 `text/unit|integration`
   并通过 `Cargo.toml` 的 `[[test]]` 接线。由于 `Cargo.toml` 在本次写集之外，采用
   「测试体在 `text/integration/`、`tests/` 只放 `#[path]` 接线」的方式同时满足两者。
   后续若允许改 `Cargo.toml`，应改为 `[[test]] name = "incremental_rebuild_evidence" path =
   "text/integration/incremental_rebuild_evidence.rs"` 并删除 `tests/` 垫片。
2. **不新增第二套指纹/计划**：`BuildInputSnapshot`/`InvalidationPlan`/`derive_artifact_key` 已经覆盖
   输入指纹与影响面，新增并行实现会让两套真相互相漂移，因此本次零 `src/` 改动。
3. **失败注入方式**：原子性用例通过「根节点 settings 变化 + 下游处理器返回 `ProcessorError`」
   构造，而不用「同 key 改输出字节」，理由见 §7 最后一条。
