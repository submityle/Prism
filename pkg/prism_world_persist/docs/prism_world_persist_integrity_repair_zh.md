# 世界持久化体检与保守修复（read-only verify + repair）

- 版本：`v0.1.0`
- 适用 crate：`pkg/prism_world_persist`
- 新增模块：`src/integrity.rs`（只读体检）、`src/repair.rs`（修复计划与原子执行）
- 状态：**SHIPPED**（`text/unit/integrity_repair_tests.rs` 10 条用例全绿）
- 测试目录：`pkg/prism_world_persist/text/unit/`（按 crate 规则，测试只放 `text/`）

## 1. 为什么不做成「顺手修一下」

既有的恢复路径（`CheckpointStore::load_at_most`、`SegmentedJournal::open_with_floor`）是**恢复期**逻辑：
`open_with_floor` 会加排他锁并重写末段，`FileJournal::open` 会截断残缺尾部。它们对「恢复自己能不能
跑通」负责，但对「磁盘上到底坏了什么、修完还是不是同一个世界」不负责任，也无法把「不可恢复」与
「已恢复」区分开。体检/修复必须是**另一条不写盘、不取锁**的路径：

1. 只读扫描：不 `create`、不 `rename`、不 `truncate`、不取 `.lock`，可在被检查目录上随便跑。
2. 独立解码：`integrity.rs` 自带 manifest / 段头 / 记录帧 / 提交帧的解码，**不调用被测的恢复代码**。
   一个信任自己被验证对象的检查器，无法把解码器的 bug 报成「损坏」。
3. 显式分级：每条诊断都带 `IssueClass`，修复计划只执行 `Safe`，其余两类附理由。

## 2. 体检（`IntegrityScanner`）

```rust
let report = IntegrityScanner::new("world.ckpt")      // 或一个 base 同时管 checkpoint + journal
    .with_journal_base("world.journal")
    .with_budget(IntegrityBudget::default_limits())
    .scan()?;                                          // Result<IntegrityReport, IntegrityError>
```

`IntegrityReport` 是**路径无关**的（不含任何 `PathBuf`/绝对路径），因此同一份字节扫两遍逐字段相同，
两个内容相同的目录也会得到相等的报告：

| 字段 | 含义 |
| --- | --- |
| `manifest()` | `Valid(ManifestRecord)` / `Missing` / `Invalid { bytes }` |
| `generations()` | 每个 `<base>.g<N>`：长度、CRC、布局（完整/差量）、覆盖 sequence、差量链长度、`GenerationVerdict` |
| `journal_status()` / `segments()` / `single_journal()` | 分段布局的每段头字段与 `LogVerdict`；单文件 `PWRJ` 布局走 `single_journal()` |
| `temporaries()` | 残留的原子写临时文件（名字 + 归属角色） |
| `diagnostics()` | 结构化诊断：`(artifact, kind, class)`，按 `(ArtifactRef, DiagnosticKind)` 全序排序 |
| `candidates()` | 可恢复候选：可用的世代（`sequence <= journal_end`），按世代号降序 |
| `latest_recoverable()` | 最新可恢复点：`(generation, sequence, source)`，`source ∈ {Empty, Checkpoint, JournalTail}` |
| `losses()` / `lost_sequences()` | 已丢失的 sequence 区间（见 §5） |
| `usage()` | 本次扫描实际消耗：文件数 / 字节 / 修复操作 / work |
| `is_clean()` | 诊断为空（注意：`Refused` 也让它不干净，这正是目的） |
| `fingerprint()` | 报告全字段的 64 位指纹，修复前用于 stale 检测 |

`LogVerdict` 把「日志文件状态」分成四种：`Complete`、`TornTail { offset, bytes }`（尾部半条记录，
只在最后一个文件上出现）、`Corrupt { offset, fault }`（帧级故障：截断 / CRC 不符 / 长度非法 /
sequence 不连续）、`InvalidHeader { fault }`（段头魔数、版本、CRC、下标不符）。

## 3. 三类修复分类

`plan_repair(&scanner)` 产出一个 `RepairPlan`：`items()` 与 `diagnostics()` 一一对应，每项带
`class`、可选 `action`、以及 `reason()`（静态字符串，稳定可断言）。计划只做决策，**不碰磁盘**。

### 3.1 可安全修复（`Safe`，有 `action`）

| 诊断 | 动作 | 为什么安全 |
| --- | --- | --- |
| `TemporaryFile` | `RemoveTemporary` | 原子写的 `.NAME.tmp-<pid>-<n>` 无任何 artifact 引用，内容从不参与恢复 |
| `SegmentTornTail`（末段） | `TruncateSegment { index, offset }` | 半条记录从未提交，丢掉它不损失任何 sequence |
| `JournalTornTail`（单文件） | `TruncateJournal { offset }` | 同上 |
| `ManifestMissing` / `ManifestInvalid` / `ManifestNamesMissingGeneration` | `WriteManifest` | 只有当提升目标**可证明不丢 sequence** 时才归入 `Safe`（见 3.4） |
| `GenerationSuperseded` | `RemoveGeneration` | 该世代已损坏且被提升动作取代，留着只会让下一次体检继续报同一处 |
| `SegmentCoveredByCheckpoint` | `RemoveSegment` | 段内全部记录都被清单覆盖；且**永不删最后一个段**（否则等于清空日志） |

### 3.2 需要人工介入（`NeedsHuman`，无 `action`）

`SegmentIndexGap`、`SegmentSequenceGap`、`SegmentOverlap`、`SegmentCoverageGap`、`SegmentEmpty`、
`SegmentCorrupt`、`SegmentInvalidHeader`、`JournalHeaderInvalid`、`JournalCorrupt`、
`CommittedGenerationDamaged`、`GenerationDamaged`，以及「存在可用世代但提升会掩盖空洞」的
`Manifest*`。

理由：这些位置**都可能藏着已提交记录**。例如中间段损坏，截断它就等于把该段之后的已提交事务一起
删掉；段与段重叠，则两个文件对同一 sequence 给出两份内容，自动选一个就是替用户决定哪份数据是真的。
工具不能替人做这种决定。

### 3.3 拒绝修复（`Refused`，无 `action`）

`GenerationUncommitted`（完整但比清单新的世代：发布它就是发布没人提交过的数据）、
`ManifestAheadOfJournal`（清单覆盖的 sequence 日志里已经没有了：任何重写都会把已丢失包装成干净）。

### 3.4 提升（promote）何时才是安全的

把旧世代提升为最新 = 重写 `<base>.manifest`，必须同时满足：

1. 该世代本身可用（`Complete` 或 `Chained`），且 `sequence >= journal_start`
   （日志已被裁剪到它之后 → 中间的日志记录已丢，提升就是丢数据）；
2. 提升目标与 `journal_end` 之间没有已报告的 `SequenceLoss`；
3. 旧清单覆盖的 sequence `<= journal_end`（否则见 `ManifestAheadOfJournal`）。

满足时 `repairable_to = Some(generation)`，类为 `Safe`；有可用世代但条件不满足 → `NeedsHuman`
（人可以先抢救中间段）；根本没有可用世代 → `Refused`（此时「修」只能得到空库）。

## 4. 原子性

`RepairPlan::apply()` 的顺序是：

1. 预算检查：`operation_count() > max_repair_ops` → `Budget { kind: RepairOps }`，不写盘。
2. stale 检查：重新扫描，指纹与计划时不一致 → `Stale { reason }`，不写盘（防止按下旧快照覆盖新状态）。
3. 快照：把每个将被触碰的路径原样读入 `Capture { path, original }`（不存在则记 `Absent`）。
4. 执行：写走 `write_atomic`（同目录 `.tmp-<pid>-<n>` + `sync_all` + `rename` + 父目录 fsync），
   截断走 `set_len` + `sync_all` + 父目录 fsync，删除走 `remove_file`（父目录 fsync）。
5. 任何一步失败 → 逆序 `restore`：原来的字节写回，原来不存在的删掉；随后返回原始错误
   （回滚也失败时返回 `Rollback { action, source, rollback }`，两个错误都不吞）。
6. 成功后重新扫描做后置条件检查：仍有 `Safe` 诊断，或 `lost_sequences` 变大 → 回滚并返回
   `Postcondition { remaining, lost_before, lost_after }`。修复**不许**扩大损失。

回滚以「逐字节恢复」为目标而不是「尽力而为」：`failed_repair_leaves_the_directory_byte_identical`
用故障注入（`text/unit/repair_test_support.rs`，线程本地计数，`arm(1)` 放行第一次变更、第二次必失败）
断言失败后目录的 `(name, bytes)` 列表与修复前完全相同。

## 5. 损失范围怎么算

`summarize()` 只走一遍日志，维护 `cursor`＝「重放能连续到达的第一个 sequence」：

1. `cursor = checkpoint_sequence`（提升目标/清单的 sequence，没有则 0）。
2. 若 `journal_start > cursor` → `[cursor, journal_start)` 丢失（日志前缀被裁掉了），`cursor = journal_start`。
3. 逐段：`segment.start > cursor` → `[cursor, segment.start)` 丢失（段间空洞）；
   - `Complete` / `TornTail` → `cursor = max(cursor, end_sequence)`（尾部队列里已提交的记录仍可重放）；
   - `Corrupt` / `InvalidHeader` → 停止推进。
4. 若因损坏停下且 `journal_end > cursor` → `[cursor, journal_end)` 丢失（损坏段之后的记录无法重放）。
5. 若清单覆盖 `covered > cursor` → `[cursor, covered)` 丢失（**最新数据已丢**的情形就在这里显式报告）。

区间排序后合并相邻区间，`lost_sequences()` 求和。`RecoveryPoint::sequence` 永远是 `cursor`——即
「真正能恢复到哪」，绝不因为修复而变大。例：清单覆盖到 6、日志只剩 2 条 → `losses = [2,6)`、
`lost_sequences = 4`、`latest_recoverable.sequence = 2`，`plan_repair` 的 `operation_count() = 0`。

## 6. 四项预算（fail-closed）

`IntegrityBudget::new(files, bytes, repair_ops, work)`，默认 4096 / 256 MiB / 64 / 4 194 304
work 单位：

| 项 | 计数口径 |
| --- | --- |
| `files` | 目录项数（每个被列出的条目计 1） |
| `bytes` | 读取前按文件长度预扣，读后再补差额（文件在读时增长也不漏） |
| `repair_ops` | 计划里的可执行动作数（`apply` 前检查） |
| `work` | 每文件 1 + 每记录帧 1（解码/遍历的粗粒度计量） |

任何一项超限立即 `IntegrityError::Budget { kind, observed, max }` 返回，**不返回**「跳过了某些
artifact 的报告」——那正是最危险的失败模式。`each_budget_rejects_one_unit_under` 对四项各减一，
逐项断言被拒。

## 7. 确定性

- 报告不含路径、不含时间、不含 pid。
- `generations` 按世代号升序，`segments` 按下标升序，`temporaries` 按名字，`diagnostics` 按
  `(ArtifactRef, DiagnosticKind)`，`losses` 排序合并。
- `fingerprint()` 用 `hash64` 覆盖报告全字段。
- 幂等：修复只执行 `Safe`；`Safe` 项被处理后重扫不再产生 ⇒ 修复后再体检 `is_clean() == true`，
  `operation_count() == 0`。`scans_are_deterministic_and_repair_is_idempotent` 断言两遍报告
  `==` 且指纹相同、修复后干净、再修一次为空操作。

## 8. 证据（`text/unit/integrity_repair_tests.rs`）

| 用例 | 断言要点 |
| --- | --- |
| `clean_directory_reports_no_issues_and_no_repair_item` | 干净目录 `is_clean()`、零 item、`operation_count()==0` |
| `torn_tail_is_dropped_and_every_committed_record_survives` | 末段半条记录 → `SegmentTornTail`；修复后干净、4 条记录全在、文件长度回到合法尾部 |
| `missing_manifest_promotes_the_newest_usable_generation` | 删清单 → `ManifestMissing` 且可安全提升为 g1/seq 4；修复后干净 |
| `manifest_naming_an_absent_generation_is_refused_not_silent` | 清单指向不存在的 g5 → 明确报错 + 拒绝自动修复，不用空库糊过去 |
| `segment_gap_and_overlap_need_a_human` | 改段头造成重叠、删中间段造成空洞 → 均 `NeedsHuman`、零可执行动作、引擎同样拒绝打开 |
| `orphan_temporary_file_is_safe_to_clean` | 孤儿 tmp → `Safe` 清理，清理后干净 |
| `failed_repair_leaves_the_directory_byte_identical` | 注入失败 → `RepairError::Io`，目录 `(name, bytes)` 逐字节不变 |
| `truncated_journal_reports_the_lost_sequence_range` | 清单 6、日志裁到 2 → `losses=[2,6)`、`lost_sequences==4`、恢复点仍是 2 |
| `each_budget_rejects_one_unit_under` | 四项预算各减一均被拒 |
| `scans_are_deterministic_and_repair_is_idempotent` | 两遍报告逐字段相等；修复后干净；二次修复零操作 |

## 9. 未完成的边界（明确不做）

- **多目录/跨设备**：只处理「同一父目录下的兄弟文件」；base 在不同目录时按各自目录扫描，不跨文件系统。
- **场景段（`scene_codec`）语义体检**：目前只校验 `PWS1` 帧能否解码、sequence 是否与清单一致，
  不做场景内容级一致性修复。
- **段合并 / 重编号**：`SegmentEmpty`、`IndexGap` 一律 `NeedsHuman`。合并会重编号后续段并改写其
  段头，属于「重建日志」，超出保守修复。
- **并发写的在线一致性**：体检不取锁，磁盘正在被另一个进程写入时可能读到撕裂快照；结论是「某一
  时刻」的，不保证与写入者线性一致。修复阶段靠 stale 指纹挡住「扫完到执行之间目录被改动」。
- **CLI / 运维入口**：只提供库 API，没有命令行工具。

## 10. 决策点

1. **`--features std`**：所有持久化模块（含本切片）都在 `#[cfg(feature = "std")]` 之后，默认
   `cargo test -p prism_world_persist --offline` 只跑 7 个纯 `core` 用例。完整证据必须带
   `--features std`（101 lib + 2 + 2）。是否把 `std` 设为默认 feature 属于 `Cargo.toml` 决策，
   本切片未改。
2. **`ManifestMissing` 且无任何世代**：视为「从未写过的空世界」，不报诊断（否则每个新目录都
   「不干净」）；只要有世代就报，且必须能证明提升不丢 sequence。
3. **`Refused` 也计入 `is_clean()==false`**：宁可让运维看到「这里有不可修复的损失」，也不让它
   显示为干净。
4. **新增 `DiagnosticKind::JournalCorrupt`**：单文件日志中段损坏既不能当 `TornTail`（那是可丢的），
   也不能复用段文件的下标型诊断，故单列一个 kind（`NeedsHuman`）。
