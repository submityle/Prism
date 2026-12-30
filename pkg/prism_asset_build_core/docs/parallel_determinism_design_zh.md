# 并行执行与确定性产物（parallel execution & determinism）设计与验收

本文记录 `prism_asset_build_core` 执行器的并行模型、确定性论证、失败语义、四项执行预算与
确定性执行报告，以及对应的可执行证据。

结论先行：**并行调度在本仓库中已存在（`src/executor.rs` 的波次 `thread::scope` 模型），本次
改动补齐的是「显式执行边界（`ExecutionBounds`）+ 确定性执行报告（`ExecutionReport`）+ 逐字节
的并行/串行等价证据」**。串行语义没有被改写：默认 `ExecutionBounds::SERIAL` 与既有入口
（`execute`/`execute_incremental`）完全等价。

## 1. 并行模型

### 1.1 线程来源

- 只有一处并发原语：`std::thread::scope`（`src/executor.rs` 波次执行处）。
- 每个波次内，**每个被分派的作业对应一个 scoped OS 线程**，该波次结束即 join 回收；没有
  常驻线程池、没有线程复用、没有后台 worker，因此进程退出时不存在悬挂线程。
- 线程数上限由 `ExecutionBounds::max_parallelism` 与既有 `max_concurrency` 共同决定：
  `wave_limit = min(max_concurrency, max_parallelism, max_in_flight_jobs)`。
- 端口选择 `EXECUTOR` 协议版本不变（`BuildExecutor { protocol_version }`），并行度不影响
  artifact key 的域分隔。

### 1.2 作业分派

1. 拓扑序来自 `BuildGraph::execution_order()`：Kahn 算法 + `BTreeSet::pop_first`，
   **同一层按 `JobId` 升序**打破平局，因此拓扑序本身确定。
2. 每个波次从就绪集（`BTreeSet<JobId>`，升序）里按声明资源 `BuildResources::reserve` 预占，
   以 `wave_limit` 截断，得到该波次的作业集合。
3. 就绪集为空但仍有未完成作业 → `BuildError::Cycle`（不空转、不死锁）。
4. 波次内作业互不依赖（依赖已在更早波次完成），因此并发执行不会读取未就绪的产物。

### 1.3 提交单点

- 唯一的提交点是循环结束后的 `transaction.commit_checked(...)`（`RevisionStore` 语义：
  `revisions/<rev>.inputs-<txid>.bin` + manifest 原子发布）。波次内不提交。
- 波次结果在应用前经过 `executor::wave_results::ordered()` 规范化：**按 `JobId` 升序排序**，
  之后的 DDC 写入/失效、缓存命中统计、报告记录都按这个顺序进行。
- 因此「提交顺序」与线程完成顺序无关：它只由图的规范序决定。

## 2. 确定性论证

产物字节不依赖并行度，理由是可分解的四步，每一步都不读时钟、不读线程身份：

| 步骤 | 决定因素 | 并行度是否参与 |
|---|---|---|
| artifact key | `derive_artifact_key(protocol_version, ordered_inputs, settings, profile, toolchain, environment)` | 否 |
| 产物内容 | 处理器对已就绪输入的纯函数结果 | 否（输入相同） |
| CAS 地址 | 产物字节的 `ContentHash`（BLAKE3） | 否 |
| manifest | `Manifest::new(revision, entries)`，entries 按资产升序 | 否 |

补充不变量：

- `ordered_inputs` 在 `prepare_job` 里由 `BTreeSet` 去重排序，依赖顺序不影响 key。
- 同一波次内两个作业产出相同字节时，CAS 内容寻址会收敛到同一个 blob（`persist_noclobber` +
  已存在则复用），这**减少**临时文件但不改变任何字节。
- 报告里的耗时用「已提交字节数 + log2 桶」表示（`JobReport::cost_units` / `cost_bucket`），
  不含真实时钟，因此报告也可逐字段比较。

### 逐字节证据

`text/integration/parallel_determinism_evidence.rs::parallelism_is_byte_identical_to_serial_execution`
对同一张图分别以 `max_parallelism = 1 / 2 / 4` 冷启动执行，逐项断言：

- manifest 长度 `580` 字节，三者**逐字节相同**，且 `manifest_hash == ContentHash::digest(&manifest)`；
- CAS 目录合计 `147` 字节（4 个 blob），三者**逐字节相同**；
- `artifact_keys` 映射与 `cache_hits` 集合相同；
- 每个作业的处理器恰好被调用一次。

实测数值（并行度 1/2/4 三者完全一致，且已作为 golden 常量写进测试）：

| 作业 | artifact key（hex） | 产物字节 |
|---|---|---|
| `JobId(1)` | `83863659391ea5d2d394228c3e2466794688e96b54d4e081d08642c0445c7769` | 21 |
| `JobId(2)` | `76253335abd50e5269f5d31d7e9cd31bf65296c74dc1b7e192a6506df14ef97b` | 42 |
| `JobId(3)` | `3c1224c6acd9a48b09bcb97af1d7779c6efd2abcafe94451a5b73e737c49b65d` | 63 |
| `JobId(4)` | `e33a1dcb2065460913b0e0f61e6c19188eed91de5ff78d217ddb1480bc00195a` | 21 |

manifest：`580` 字节，`BLAKE3 = 283f753691b1ba582783778084522b3ebb53114c35a6b0dfda92ef3e07b91045`
（测试同时断言 `manifest_hash == ContentHash::digest(&manifest)`，因此「哈希相同」不是自证）。
CAS：`147` 字节 / 4 个 blob。

## 3. 失败语义

- 波次内某个作业失败时，**同波次其余作业已经跑完**（`thread::scope` 必须 join），不会被强杀；
  这与「取消」不同，是有意选择：scoped 线程不可安全中断，跑完再丢弃比留下半写文件更可控。
- 失败按 `JobId` 升序取**第一个**错误作为主错误（`primary_error`），同波次里规范序更靠后的
  失败作业与成功作业在报告里记为 `JobOutcome::Abandoned`，主错误作业记为 `Failed`；
- 更晚波次中从未被分派的作业记为 `JobOutcome::NotRun`，并同时出现在 `report.not_dispatched`；
- 事务**不提交**，`current_revision` 不变，已写入 CAS 的 blob 成为不可达垃圾（下次构建可复用，
  不影响正确性）；
- 证据：`failed_job_publishes_nothing_and_reports_the_rest` 断言 `current_revision() == None`、
  无 rev0 manifest、DDC 为空、同波次兄弟作业（`JobId(4)`）确实跑完一次并被记为 `Abandoned`
  且其 21 字节产物留在 CAS（不可达垃圾）、更晚作业未启动（`calls == 0`）且出现在
  `not_dispatched`。

## 4. 四项执行预算（fail-closed）

`ExecutionBounds` 的四个字段各由一个检查点把关。全部在**可能改变状态之前**拒绝：

| 字段 | 拒绝时机 | 错误 | 状态影响 |
|---|---|---|---|
| `max_parallelism` | 引擎入口第一行（`bounds.checked()`） | `ResourceError::ZeroParallelism` | 无任何写入 |
| `max_in_flight_jobs` | 同上 | `ResourceError::ZeroInFlightJobs` | 无任何写入 |
| `max_resident_bytes` | 波次 join 之后、该波次缓存写入之前 | `ResourceError::ExceedsResidentBytes` | 不改 DDC/manifest；已写 CAS 成为垃圾 |
| `max_temp_files` | 波次分派之前（按需精确推导） | `ResourceError::ExceedsTempFileBudget` | 无任何写入 |

实现要点：

- `checked()` 按声明顺序报告**第一个**越界字段，因此拒绝结果可复现。
- 临时文件数由 `temp_files_for(jobs, two_run_gate)` 精确推导：`CasWriter::begin_write` 每个
  在飞作业恰好创建 1 个临时文件，开启双跑确定性门时同时持有 2 个；因此无需给 CAS 加计数器
  （避免侵扰 40+ 个既有 CAS 测试），预算在分派前即可判定。
- 常驻字节按波次实测：`resident_bytes = Σ 已提交产物字节`（缓存命中的作业计 0）。这是
  「产物驻留」上界，不是分配器沙箱（模块文档已声明该边界）。
- 证据：`each_execution_bound_reduced_by_one_fails_closed` 对四项各减一，断言被拒、错误精确、
  `report.outcome == Failed`、`report.is_empty()`、无 manifest、CAS 未增长。

## 5. 确定性执行报告

`pub struct ExecutionReport`（`src/executor/report.rs`）字段：

| 字段 | 含义 |
|---|---|
| `revision` | 目标修订号 |
| `bounds` | 本次生效的执行边界 |
| `waves: Vec<WaveReport>` | 每波 `{index, jobs, resident_bytes, temp_files}`，jobs 升序 |
| `jobs: BTreeMap<JobId, JobReport>` | 每作业 `{wave, dependencies, blocked_by, cache_hit, cost_units, cost_bucket, output_bytes, outcome}` |
| `peak_in_flight_jobs` / `peak_resident_bytes` / `peak_temp_files` | 三个「在飞」峰值 |
| `not_dispatched: Vec<JobId>` | 因失败从未分派的作业，升序 |
| `outcome: ReportOutcome` | `Published` / `Failed` |

确定性来源：

- `waves`、`jobs`、`not_dispatched`、`blocked_by`、`dependencies` 全部有序（`Vec` 升序 /
  `BTreeMap`），不依赖完成顺序；
- `blocked_by` = 依赖中「恰好落在上一个波次」的那些（`wave - 1`），用于后续调度优化（关键路径、
  可提升的串行段），它是图结构函数，不是计时；
- 无真实时钟、无线程 id、无采样顺序；
- 证据：`execution_report_is_identical_across_repeated_runs` 断言同一并行度下两次冷构建的报告
  **结构体逐字段相等**（`assert_eq!(first, second)`）；跨并行度（2 vs 4）则断言每个作业的
  `outcome`/`cost_units`/`cost_bucket`/`output_bytes`/`cache_hit`/`dependencies` 相同，而
  `waves` 形状与 `bounds` 随并行度变化——这正是「调度视图可变、产物与成本不变」的边界。

入口：

```rust
// 只取结果
EXECUTOR.execute_bounded(&graph, &specs, &store, &mut ddc, revision, bounds, verify)?;
// 连报告一起取
let reported = EXECUTOR.execute_bounded_reported(/* 同上 */);
let report = reported.report;
let result = reported.into_result();
```

## 6. 验收证据清单

文件：`text/integration/parallel_determinism_evidence.rs`（5 项，全部通过）

| 测试 | 断言要点 |
|---|---|
| `parallelism_is_byte_identical_to_serial_execution` | 1/2/4 并行度下 manifest 580B / CAS 147B 逐字节相同，哈希相同，作业各执行一次 |
| `rebuild_closure_is_independent_of_parallelism` | 根节点 settings 变化后，1/2/4 下重建集合恒为 `{1,2,3}`、独立作业 4 不重建，且增量 rev1 manifest 逐字节相同 |
| `failed_job_publishes_nothing_and_reports_the_rest` | 单作业失败：无提交、`current_revision` 不变、`Failed`/`Abandoned`/`NotRun` 可断言 |
| `each_execution_bound_reduced_by_one_fails_closed` | 四项预算各减一被拒，且状态不变 |
| `execution_report_is_identical_across_repeated_runs` | 同输入两遍报告逐字段相同（并行度 2） |

基线对账：改动前 `cargo test -p prism_asset_build_core --offline` 为 38 个 target / 603 passed；
改动后 39 个 target / 608 passed（新增 1 个 target 5 项），0 失败。

## 7. 边界与未做事项

- **没有线程池**：波次内一次性 spawn，波次间不保留线程。若后续需要降低 spawn 开销，可换成
  固定 worker + 通道，但必须保持「应用序 = 规范序」这一不变量。
- **不可中断**：scoped 线程无法安全强杀，失败语义是「同波次跑完再丢弃」，不是取消。
- **常驻字节是产物字节上界**：不是分配器/页表级内存额度，处理器内部临时分配不受约束。
- **临时文件按写句柄推导**：若将来引入一个作业多写者的路径，必须同步更新
  `temp_files_for`，否则预算会低估。
- **报告不含耗时**：只有字节成本与桶号。真实耗时若需要，只能作为显式排除在确定性比较之外的
  可选字段新增。

## 8. 决策点

1. **默认串行**：`ExecutionBounds::default() == SERIAL`（1/1/unbounded/unbounded），既有入口
   零行为变化；并行必须显式请求。
2. **边界独立参数而非 `BuildObservationOptions` 新字段**：后者在 `tests/build_observation.rs`
   有 19 处结构体字面量构造，加字段会破坏测试写集之外的代码。
3. **不加 CAS 临时文件计数器**：以「每在飞作业 1 个写句柄（双跑门 2 个）」精确推导，避免改动
   CAS 热路径与既有 40+ 测试。
4. **residency 检查放在波次 join 之后**：只有跑完才知道真实产物大小；此时 DDC 尚未写入，
   因此拒绝不会留下缓存半状态。
