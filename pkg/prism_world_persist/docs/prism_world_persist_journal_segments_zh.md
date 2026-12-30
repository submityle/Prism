# 分段日志与恢复上界（PWJS 段）

目标：解决两个持久化问题。日志无限增长会让每次启动的重放代价随历史线性上涨；单文件日志一旦损坏，会把全部历史一起带走。做法是把日志滚成 `<base>.j<seq>` 段文件，让恢复只从「快照覆盖到的 sequence 之后」开始，并让「末段截断」可修复、「中间段损坏」fail-closed。

## 1. 范围与依赖方向

新模块 `src/journal_segments.rs`（`#[cfg(feature = "std")]`）是 `FileJournal`（`src/durable.rs`，单文件 v2 日志）之外的**独立**实现。第二轮接入时对 `durable.rs` 只做了「共享提交帧字节」的最小改动（`commit_payload`/`decode_commit`/`encode_raw_record`/`COMMIT_SEQUENCE` 提为 `pub(crate)`，恢复逻辑与 `RecoveryReason` 未动），`checkpoint.rs` 仍未改动；统一入口见 `src/persistent.rs`（§11）。不涉及 `Cargo.toml`/`Cargo.lock`。它复用既有能力：

| 复用项 | 来源 | 用途 |
| --- | --- | --- |
| `AppendOnlyLog::starting_at(sequence)` | `src/log.rs`（本次新增） | 只物化 `>= floor` 的记录，`next_sequence` 从 floor 起 |
| `encode_transaction` / `decode_transaction` | `src/codec.rs` | 记录 payload，与 v2 日志逐字节同格式 |
| `checksum32` | `src/hash.rs` | 段头与记录的 CRC-32 |
| `Snapshot::new` / `Timeline::replay` | `src/timeline.rs` | 快照 + 尾事务重放出 `WorldState` |
| `CheckpointStore::{load, load_at_most, save}` | `src/checkpoint.rs` | 恢复起点（floor）与「已提交」判定 |

`SegmentedWorld` 是组合层：一个 `CheckpointStore` + 一个 `SegmentedJournal` + 重放出的 `WorldState`。

## 2. 段格式与命名

文件命名 `<base>.j<index>`（`<base>` 如 `world.journal`，则 `world.journal.j0`、`world.journal.j1`…），独占锁文件 `<base>.lock`（`File::try_lock`，`WouldBlock` → `SegmentError::Locked`），临时文件 `<base>.j<index>.tmp-<pid>-<counter>` 只用于建段。

```
segment file = header(32B) ‖ record*            record = payload_len u32le | sequence u64le | payload | crc32 u32le

header(32B):
  0..4    magic        "PWJS"
  4..8    version      u32le  1 = 只装独立记录；2 = 还可能有提交帧（见 §11）
  8..16   index        u64le  段索引，必须等于文件名里的数字
  16..24  start_seq    u64le  段内第一条记录的 sequence
  24..28  reserved     0
  28..32  crc32        u32le  只覆盖前 28 字节
```

记录帧与 v2 日志完全一致（`12 + payload + 4`，CRC 覆盖 12B 头 + payload），所以 `encode_transaction` 的字节既可直接写进单文件日志，也可写进段文件；`MAX_RECORD_PAYLOAD = 16 MiB`。段头 CRC 让「段头被改写」和「段头被截断」都能区分出来：完整但 CRC 不符 → `InvalidHeader`/`CorruptSegment`，不足 32 字节 → 末段丢弃、非末段 `TruncatedHeader`。

**版本策略**：新建段一律写 version 1，只有「必须装提交帧」时才升到 2 —— 空段原地重写段头（不留下空段，否则恢复会按非末段空段判错），非空段滚到新段再写。因此只做单条 `append` 的日志与改造前**逐字节相同**，既有 16 条段测试与 `journal_process_lock` 的字节断言零改动。

## 3. 滚动策略

`SegmentLimits` 的滚动参数由 `with_rolling(max_records_per_segment, roll_bytes)` 给出；`append` 在写记录**之前**判断是否需要滚到下一段：

```text
roll = active.records > 0 && (active.records >= max_records_per_segment
                              || active.bytes + record_len > roll_bytes)
```

- 只按「记录数」或「字节」两种触发器，二者取或；空段永不滚（`records > 0` 才成立），因此不会产生空段。
- 滚动 = `create_segment(index+1, transaction.sequence())`：写临时文件 → `sync_all` → `rename` → `sync` 目录；新段头里的 `start_sequence` 就是即将写入的第一条记录，跨段连续性由构造保证。
- 默认值 `DEFAULT_SEGMENT_LIMITS = SegmentLimits::new(8, 1 MiB, 8 MiB, 1_048_576).with_rolling(4096, 1 MiB)`：最多 8 段、单段 ≤ 1 MiB、日志总量 ≤ 8 MiB、单段 ≤ 4096 条、每次恢复最多重放 1_048_576 条。
- 追加失败（`write_all`/`sync_all` 出错）会把文件 `set_len` 回滚到写入前的边界并 `poisoned = true`；回滚也失败则返回 `RollbackFailed { operation, rollback }`（两个错误都保留）。滚动本身失败同样 poison，句柄之后只能丢弃重开。

## 4. 回收策略与 checkpoint 的原子交互

`SegmentedJournal::prune_covered(covered_sequence)` 删除**完全被快照覆盖**的段前缀：保留从「第一个 `end_sequence > covered_sequence` 的段」开始的一切，并且 `while segments.len() > 1`（活动段永不删除）。删文件后 `sync` 目录；`PruneOutcome { removed, first_retained, bytes_reclaimed }`。

原子性靠**顺序**保证，而不是靠事务：

1. `CheckpointStore::save` 的提交点是 manifest 的 `rename`（既有语义）；
2. `SegmentedWorld::prune_covered_segments()` 的 covered sequence **只从已提交 manifest 读**（`store.load()`），不接受调用方传参 —— 未提交的 checkpoint 不可能触发删段，无 checkpoint 时返回 `NoCommittedCheckpoint`；
3. 于是崩溃只可能停在「manifest 已提交、段还没删」，恢复时多几个段而已（重放 floor 之前只需校验不需解码），绝不会出现「清单指向的 sequence 所在段已被删除」。

反过来的危险组合也有明确语义：段被删到 floor 之前 → `CoverageGap { floor, first_retained }`（不静默从更晚的段开始重放）；manifest 超前 journal（`floor > end_sequence`）→ `ManifestAheadOfJournal`，`SegmentedWorld::open` 用 `load_at_most(end)` 回退到更旧的代并以新 floor 重开，`report().rollback()` 记录 `AheadOfJournal`。

## 5. 恢复流程与重放上界

`SegmentedJournal::open_with_floor(base, limits, floor)` 分三段式，**这个顺序本身就是不变量**：

1. **只读校验**：`scan_segment_indices` 列出 `<base>.j*` 的索引（升序）→ 逐个打开：段头 magic/version/CRC/`header.index == 文件名` → 索引必须连续（否则 `MissingSegment`）→ 首段 `index == 0` 时 `start_sequence` 必须为 0；首段 `start_sequence > floor` → `CoverageGap`；后续段 `start_sequence` 与上一段 `end_sequence` 比较：`<` → `SegmentOverlap`，`>` → `SegmentGap` → 逐记录读帧、校验 CRC，`sequence` 必须精确连续（`expected` 从段头 `start_sequence` 递增，否则 `SequenceMismatch`），`>= floor` 的记录才 `decode_transaction` 并 `log.append`（`< floor` 的记录只验 CRC 与序列，不物化）→ 非末段 `records == 0` → `EmptySegment`。
2. **预算判定**：`check_segment_budgets`（段数/单段字节/总字节/重放记录数）在任何修复写入**之前**执行。
3. **应用修复**：末段有缺陷 → `Truncate { valid_end }`（`set_len` + `sync`）或整段丢弃重建（文件不足 32 字节）→ 生成 `SegmentRecovery { segment_index, truncated_bytes, reason }`。非末段任何缺陷都在第 1 步就 `CorruptSegment { index, offset, reason }`，不截断、不跳过。

`replay_plan()` 给出可断言的启动上界：

```text
covered_segments      = [段 end_sequence <= floor]           （可被 prune 丢弃的段）
first_replayed_segment = 第一个 end_sequence > floor 的段
replay_upper_bound    = end_sequence - floor                 （= 恢复最多重放的记录数）
```

推导：floor 之前的记录已被快照覆盖，`Timeline::replay` 只会应用 `sequence >= floor` 的记录；floor 之后的记录按 sequence 严格连续（段间缺号/重叠已在打开时拒绝），所以「需要重放的记录数」精确等于 `end_sequence - floor`，这正是 `max_replay_records` 预算所比较的量（`check_segment_budgets` 与 `append` 的 `projected_replay` 都用它）。`SegmentWorldReport::{base_generation, base_sequence, replayed_transactions, replay_upper_bound, covered_segments, rollback, journal_recovery}` 把「实际重放了几条」和「上界」都暴露出来，测试可以直接断言二者相等。

## 6. 截断与中间损坏的语义

| 情形 | 行为 |
| --- | --- |
| 末段整体不足 32B、magic/CRC 坏 | 丢弃整段并重建空段（`start_sequence` 取上一段 end 或 floor），`truncated_bytes = 原文件长度`，`reason = InvalidHeader` |
| 末段某条记录被截断 | 截到最后一个完整记录，`truncated_bytes = 文件长度 - valid_end`，`reason = TruncatedRecord` |
| 末段末条 CRC 错 | 同上，`reason = ChecksumMismatch`；该记录之后一律丢弃 |
| 末段 payload 解不出来 | `reason = InvalidPayload` |
| 末段记录 sequence 不连续 | `reason = SequenceMismatch` |
| 记录落到 `AppendOnlyLog::append` 的校验失败 | `reason = LogValidation` |
| 非末段的上述任何缺陷 | `CorruptSegment { index, offset, reason }`，不产出部分状态、不写盘 |
| 段缺失/索引不连续 | `MissingSegment { expected, actual }` |
| 段间 start 与上段 end 不等 | `SegmentGap` / `SegmentOverlap` |

关键细节：**`cut` 恰好落在记录边界（含 `cut == 32`）时是干净尾部** —— `recovery()` 为 `None`、丢弃 0 字节；只有非边界截断才会产生 `SegmentRecovery`。所以「丢弃字节数」的可断言形式是 `recovery().map(truncated_bytes).unwrap_or(0) == 期望`，而不是「一定有 recovery」。

## 7. 四项预算

`SegmentLimits` 四个上限都是**闭区间**（恰好等于上限可接受，超一即拒绝），任一越界都在写入前返回，目录保持零写入：

| 预算 | 越界错误 | 检查点 |
| --- | --- | --- |
| `max_segments` | `SegmentCountExceeded { segments, max }` | 打开时 + `append` 需要滚动时 |
| `max_segment_bytes` | `SegmentBytesExceeded { segment, bytes, max }` | 打开时（逐段）+ `append`（投影到滚动后的目标段） |
| `max_total_bytes` | `TotalBytesExceeded { bytes, max }` | 打开时（所有段求和）+ `append`（含新段头） |
| `max_replay_records` | `ReplayBudgetExceeded { records, max }` | 打开时（`end - floor`）+ `append`（`end + 1 - floor`） |

`SegmentLimits::normalized()` 兜底：`max_segments >= 1`、`max_segment_bytes >= 32`、`roll_bytes ∈ [32, max_segment_bytes]`、`max_records_per_segment >= 1`，避免 `0` 上限退化成「永远不可写」。

## 8. 可执行证据（`text/unit/journal_segments_tests.rs`，16 项）

fixture：`batch(n)` 生成 `sequence = 0..n`、`FieldId(1) → OverrideValue::Integer(i)` 的事务（object `PersistentId(99)`、actor 7）；参照状态由 `reference_state` 直接 `apply_delta` 得到；`directory_state(dir)` 取「文件名 → 全部字节」快照用于「目录零写入」断言。

1. `rolling_keeps_sequences_contiguous_and_state_equal`：`with_rolling(3, 1 MiB)` 写 10 条 → 4 段，`start_sequence` 逐段等于上段 end、无空段；重开后 `end_sequence == 10`、段数仍 4、状态与内存参照相等，且 `encode_snapshot` 字节与「不滚动的同一状态」逐位相同；顺带校验 `j0` 段头 magic/version/index/start/CRC。
2. `missing_middle_segment_is_reported`：删 `.j1` → `MissingSegment { expected: 1, actual: 2 }`。
3. `sequence_gap_between_segments_is_reported`：把 `.j1` 的 `start_sequence` 改成 7 并重算头 CRC → `SegmentGap { previous_index: 0, previous_end: 3, next_start: 7 }`。
4. `overlapping_segments_are_reported`：改成 1 → `SegmentOverlap { previous_index: 0, previous_end: 3, next_start: 1 }`。
5. `every_tail_prefix_recovers_the_last_complete_record`：对末段每一个前缀（`0..=full.len()`）逐一重开：状态 == 前 `complete` 条记录的参照态、`end_sequence == complete`、`discarded == cut < 32 ? cut : cut - valid_end`；边界截断 `discarded == 0` 且无 `recovery`。
6. `damaged_tail_checksum_reports_discarded_bytes`：翻末记录末字节 → `ChecksumMismatch`、丢弃 = 末记录长度、`end_sequence == 2`、状态只到第 2 条。
7. `damaged_middle_segment_fails_closed_without_writes`：翻段 0 的 payload → `CorruptSegment { index: 0, offset: 32, reason: ChecksumMismatch }`，且目录字节与打开前完全一致（不修复、不截断）。
8. `replay_bound_only_covers_segments_after_the_floor`：3 段 × 2 条（6 条），用独立 `CheckpointStore` 提交 `Snapshot::new(4, …)` 后 `SegmentedWorld::open`：`floor == 4`、`replayed_transactions == 2 == replay_upper_bound`、`covered_segments == [0, 1]`、`first_replayed_segment == Some(2)`、`log().len() == 2`、state 仍等于全 6 条参照态。
9–12. `segment_count_budget_…` / `segment_bytes_budget_…` / `total_bytes_budget_…` / `replay_budget_is_inclusive_and_rejects_off_by_one`：先用 `footprint` 量出真实足迹（4 条 / 2 段），以「恰好等于」的四项上限打开成功，再各自减一打开失败（对应 `Segment{Count,Bytes,TotalBytes,Replay}…` 变体），且失败后目录字节不变。
13. `append_rejected_by_budget_writes_nothing`：`max_segments = 2` + `with_rolling(1, …)`，第 3 条追加 → `SegmentCountExceeded { segments: 3, max: 2 }`，`end_sequence`、段数、目录字节均不变（句柄仍可用）。
14. `prune_requires_a_committed_checkpoint_and_is_idempotent`：无 checkpoint 时 prune → `NoCommittedCheckpoint`；`checkpoint() == 1` 后 prune → `removed == [0]`、`first_retained == 1`、`.j0` 消失；重开 `replayed == 0`、`upper_bound == 0`、只剩 1 段、状态仍正确；重复 prune → `removed` 为空、`bytes_reclaimed == 0`。
15. `checkpoint_ahead_of_journal_rolls_back_to_an_older_generation`：两次 checkpoint 得 gen1/gen2，把段截到 1 条后重开 → 回退到 gen1（`base_generation == Some(gen1)`、`base_sequence == 1`、`rollback().is_some()`），`replayed == 0`、状态等于 1 条参照态。
16. `journal_starting_after_the_floor_is_a_coverage_gap`：删掉 `.j0` 使最早保留段 start 2 > floor 0 → `CoverageGap { floor: 0, first_retained: Some(2) }`，目录不变。

## 9. 验证（真实执行）

`CARGO_TARGET_DIR=/private/tmp/prism-t-jseg CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`：

- `cargo test -p prism_world_persist --features std --offline`：lib **64 passed**（既有 48 + 新增 16）+ `text/integration/checkpoint_recovery.rs` 2 + `tests/journal_process_lock.rs` 2，连续两轮全绿；doc 测试 0。
- `cargo test -p prism_world_persist --offline`（默认 feature）：lib **7 passed**（与基线一致，分段模块只在 `std` 下编译）。
- `cargo fmt -p prism_world_persist -- --check`：干净。
- `cargo clippy -p prism_world_persist --features std --all-targets --no-deps --offline -- -D warnings`：新增/修改文件零告警；既有告警未修 —— 1 条 `src/log.rs` `explicit_counter_loop`（因本次在 `log.rs` 增加 `starting_at`，行号由 100 移到 116，代码本身未动）与 `tests/journal_process_lock.rs` 里 8 条 `needless_borrow*`。

## 10. 边界与决策点

- **为什么不改 `durable.rs`**：任务描述把 `src/log.rs` 说成「日志 v2 `PWRJ`」，实际 v2 单文件日志在 `src/durable.rs`，而 `src/log.rs` 只是内存 `AppendOnlyLog`。`durable.rs` 不在写集内，所以分段实现独立成模块，`FileJournal` 保持原样（既有的 v2 日志与 `journal_process_lock` 行为不受影响）。
- **段格式为什么不直接复用 v2 文件头**：v2 头是 8 字节且无段身份，无法表达「段落 index / start_sequence」，也无法在滚动后判定「这一段本该从哪里开始」；32 字节段头把这两个字段纳入 CRC。
- **重放上界是「精确值」而非「保守值」**：因为段间连续性在打开时已被强制校验，`end - floor` 就是需要重放的记录数，没有空洞可跳过；代价是 `max_replay_records` 只能靠 checkpoint + prune 压低（`replay_plan().covered_segments` 指明可删段）。
- **未做**：跨段事务的批量提交帧（v2 的 `PBAT`）在分段日志里没有对应实现 —— `SegmentedJournal::append` 逐条记录、逐条 `sync`，所以只保证单记录原子；批量提交语义仍属 `FileJournal`。段的压缩/归档、跨设备 rename 的掉电验证也未做（只验证 `set_len`/rename 的进程内语义）。
- **`SegmentedWorld::checkpoint` 用 `journal.cursor()` 作为快照 sequence**：即「第一个未覆盖的序号」，与 `Snapshot::new` 的既有约定一致；调用方若直接用 `CheckpointStore::save` 需自行保证 sequence 与日志尾对齐。
- **重启后的段索引不回卷**：prune 只删前缀文件，索引继续递增；所以索引连续性是「无洞」判定，而不是「从 0 开始」。
- 环境级偶发（与本模块无关，未修）：并行跑整套期间共观察到 3 次偶发失败，全部落在既有测试上，且都能单独重跑通过 —— `checkpoint::checkpoint_tests::journal_truncation_never_silently_drops_confirmed_writes` 1 次（`["cut 13: Journal(Locked)"]`，即 `File::try_lock` 拿到 `WouldBlock`）与 `durable::journal_fault_tests::append_faults_poison_even_when_rollback_succeeds_and_preserve_both_errors_when_it_fails` 2 次。同期的统计：`-- --skip journal_segments`（只跑既有 48 条）连续 4 轮全绿；含本模块的整套连续 16 轮全绿；`--test-threads=2` 与 `=16` 均绿。本模块不读写 `durable.rs` 的任何状态，16 条新测试在全部运行中 0 失败，因此判定为既有锁敏感测试在并行 I/O 负载下的抖动，未做改动（`tests/**` 与 `durable.rs` 不在写集内）。

## 11. 批量提交帧（`PBAT`）与统一入口

### 11.1 帧形状

`SegmentedJournal::append_batch(&[Transaction])` 把一个批次写成**一段连续字节**，其中成员记录的 `payload_len` 最高位（`BATCH_MEMBER_FLAG = 1 << 31`）置 1 作为标记；`payload` 上限 16 MiB，远小于 `2^31`，所以标记位与真实长度不可能冲突。成员序列之后紧跟一条提交记录：

```
frame = member(0) ‖ … ‖ member(n-1) ‖ commit
member = (payload_len | 1<<31) u32le | sequence u64le | payload | crc32 u32le
commit = 20 u32le | COMMIT_SEQUENCE(= u64::MAX) u64le | payload | crc32 u32le
commit.payload = "PBAT" | count u32le | start u64le | hash u32le      // 20 B，与 v2 日志同字节
hash = checksum32(成员记录原始字节按序拼接)      // 覆盖每个成员的 16B 头 + payload + CRC
```

`member` 的 CRC 仍覆盖**原始** 12B 头字节（含被置位的标记位），所以标记位被改动同样会被 CRC 抓住。提交帧的编码/解码与 v2 单文件日志共用同一份实现（`durable.rs` 的 `commit_payload`/`decode_commit`），两边字节布局不会漂移。

### 11.2 原子性论证

写侧只有两次系统调用：一次 `write_all`（整帧）+ 一次 `sync_all`；帧从不跨段（写前一次性算好是否滚动，放不下直接 `BatchExceedsSegment`）。因此崩溃只可能把帧截断在任意字节位置，而不可能让它落进两个段。

恢复侧的关键是**成员记录永不单独发布**：`scan_segment` 把成员累积进 `pending: PendingBatch`，只有遇到 commit 记录并同时通过

1. `decode_commit` 可解（`PBAT | count | start | hash`），
2. `count == 成员数`、`start == 批首 sequence`，
3. `hash == checksum32(成员原始字节)`，
4. 每条成员的 sequence 与期望序列逐条相等，

才用 `log.append_batch(&batch.transactions)` 一次性物化整批，`records += members`。任一条件不成立，修复点退回**批首帧起始**（`repair_offset`），于是「半批」根本不存在：要么整批可见，要么一条都不可见。恢复原因细分三类：`BatchIncomplete`（末尾成员没有 commit）、`BatchChecksumMismatch`（hash 不符）、`BatchShapeMismatch`（count/start 不符、批内混入独立记录、或无成员的孤立 commit）。末段可修复并显式报告丢弃字节数；非末段一律 `CorruptSegment` fail-closed。

### 11.3 统一入口（`src/persistent.rs`）

```
JournalLayout::Single              → PersistentWorld::Single(CheckpointedWorld)   // PWRJ 单文件
JournalLayout::Segmented(limits)   → PersistentWorld::Segmented(SegmentedWorld)   // PWJS 分段
```

`PersistentWorld` 暴露同一组操作：`open` / `append` / `append_batch` / `checkpoint` / `checkpoint_and_prune` / `state` / `report`。`PersistentReport { layout, base_generation, base_sequence, replayed_transactions, replay_upper_bound, truncated_bytes, fault }` 把两种布局的恢复结果归一化，`PersistentFault` 用 v2 日志的词汇（`Truncated` / `ChecksumMismatch` / `InvalidPayload` / `SequenceMismatch` / `LogValidation` / `InvalidHeader`），映射关系：

| 分段原因 | 单文件原因 | 归一化 |
| --- | --- | --- |
| `TruncatedRecord`、`BatchIncomplete` | `Truncated` | `Truncated` |
| `ChecksumMismatch`、`BatchChecksumMismatch` | `ChecksumMismatch` | `ChecksumMismatch` |
| `InvalidPayload`、`BatchShapeMismatch` | `InvalidPayload` | `InvalidPayload` |
| `SequenceMismatch` | `SequenceMismatch` | `SequenceMismatch` |
| `LogValidation` | `LogValidation` | `LogValidation` |
| `TruncatedHeader`、`InvalidHeader` | —— | `InvalidHeader` |

`PersistError` 是两个既有错误枚举的薄包装（`Single(CheckpointError)` / `Segmented(SegmentError)`），不新增失败语义，也不吞掉 `source`。

### 11.4 兼容策略

| 场景 | 行为 |
| --- | --- |
| 既有 v1 段（含旧版本写出的段） | 照旧读取与重放；单条 `append` 继续写独立记录，文件字节不变 |
| v1 段上第一次 `append_batch` | 空段：原地重写 32B 段头升到 v2（不留空段）；非空段：滚到新 v2 段再写整帧 |
| v2 段上的单条 `append` | 允许（v2 是 v1 的超集） |
| 唯一入口未迁移的调用方 | `PersistentWorld` 是包装层，`FileJournal`/`CheckpointedWorld`/`SegmentedJournal` 的公开 API 与错误类型全部保留 |
| `prune` 在 `Single` 布局 | 返回 `Ok((generation, None))`，明确表示「单文件没有可回收前缀」，而不是假装成功删了东西 |

### 11.5 checkpoint 与 prune 的顺序证据

`SegmentedWorld::checkpoint_and_prune()` 固定顺序：先 `CheckpointStore::save`（提交点 = manifest 的 `rename`），再 `prune_covered_segments()`（covered sequence 只从已提交 manifest 读）。因此：

- **清单提交后崩溃**：恢复只看得到「多几个段」，重放从 manifest 的 sequence 起、`replayed_transactions == 0`，已确认写入一条不丢（`committing_before_pruning_can_only_leave_extra_segments` 用「只 checkpoint 不 prune」模拟这次崩溃）。
- **段删除后崩溃**：prune 保留「第一个 `end_sequence > covered` 的段」，所以 manifest 指向的 sequence 所在段一定还在；`pruning_between_batches_keeps_later_writes_recoverable` 在 prune 之后继续写批量帧并再次恢复，状态覆盖全部已确认写入。

### 11.6 预算（本轮新增两项，共六项）

| 预算 | 越界错误 | 语义 |
| --- | --- | --- |
| `max_batch_records` | `BatchRecordsExceeded { transactions, max }` | 一次提交的成员条数（默认 65 536，与 v2 常量同值） |
| `max_batch_bytes` | `BatchBytesExceeded { bytes, max }` | 一次提交的整帧字节（默认 64 MiB） |
| `max_segment_bytes` | `BatchExceedsSegment { batch_bytes, max }` | 段头 + 整帧必须装进一个段 |
| 其余四项 | 同 §7 | 段数 / 段字节 / 总字节 / 重放记录 |

全部 fail-closed：任一越界都在写任何字节**之前**返回，目录字节保持零变化（`batch_budgets_are_inclusive_and_reject_without_writing` 逐项验证「恰好等于可接受、减一被拒、拒绝后目录零写入、句柄仍可用」）。`normalized()` 把 `max_batch_records` 夹到 `[1, 65 536]`（保证 `decode_commit` 的 count 一定可表示），`max_batch_bytes >= 1`。

## 12. 本轮新增的可执行证据

`text/unit/journal_batch_tests.rs`（7 项，挂在 `journal_segments.rs` 内，可直接访问私有项）：

1. `a_batch_is_all_or_nothing_at_every_truncation_point`：量出一帧，对 `0..frame.len()` 每一个截断点重开一次 —— 要么整批 `n` 条全在，要么 0 条，且恢复原因与丢弃字节数精确（这一条就是「写一半崩溃」）。
2. `a_missing_commit_frame_discards_the_whole_member_run`：删掉 commit 记录 → `BatchIncomplete`，成员一条不发布。
3. `a_damaged_commit_frame_falls_back_to_the_previous_frame`：对第二批的成员 CRC / commit hash / count / start 各破坏一处 → 回退到上一完整帧（第一批 `n` 条仍在），恢复原因分别是 `ChecksumMismatch` / `BatchChecksumMismatch` / `BatchShapeMismatch` / `BatchShapeMismatch`，截断点 == 批首；随后重写第二批能完整恢复，证明恢复没丢写入。
4. `a_batch_frame_never_spans_two_segments`：`with_rolling(1, …)` 下批帧整段落在新段，段头为 v2，段内记录数不计 commit。
5. `a_legacy_segment_stays_readable_and_upgrades_only_for_batches`：手写 v1 段 → 可读、单条 `append` 不升版本；`append_batch` 后滚出新 v2 段，旧段字节不变。
6. `batch_budgets_are_inclusive_and_reject_without_writing`：批内记录数 / 帧字节 / 段容量 / 段数 / 总字节 / 重放记录六项各「恰好通过、减一被拒」，拒绝后目录零写入。
7. `an_empty_batch_writes_nothing`：空批不写任何字节、`cursor` 不变。

`text/unit/persistent_entry_tests.rs`（6 项，挂在 `persistent.rs` 内）：

1. `both_layouts_recover_the_same_world_bit_for_bit`：同一组「单条 + 批量 + 单条 + checkpoint + 批量」经两种布局写入，`encode_snapshot` 出来的世界状态**逐位相同**。
2. `both_layouts_normalize_tail_damage_to_the_same_fault`：两种布局各自截尾 → `fault == Truncated`、丢弃的是整条记录（不是残缺字节）、恢复出的前缀状态逐位相同；字节数差异只来自两种记录帧的头/尾长度。
3. `committing_before_pruning_can_only_leave_extra_segments`：清单提交后崩溃（只 checkpoint 不 prune）→ 多几个段、`replayed == 0`、状态完整；随后 `checkpoint_and_prune` 删掉被覆盖前缀，再恢复仍完整，且 `open` 自己从不 prune。
4. `pruning_between_batches_keeps_later_writes_recoverable`：prune 之后继续写批量帧并恢复，状态覆盖全部已确认写入。
5. `the_single_layout_reports_no_prunable_prefix`：`Single` 布局 `checkpoint_and_prune` 返回 `None` 且字节不变。
6. `a_batch_that_does_not_fit_the_segment_budget_is_rejected_by_both_layouts`：同一超大批次在两种布局都被拒，且都不写字节（分段侧 `BatchExceedsSegment`）。

## 13. 本轮验证（真实执行）

`CARGO_TARGET_DIR=/private/tmp/prism-t-pint CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`：

- `cargo test -p prism_world_persist --features std --offline`：lib **77 passed**（既有 64 + 新增 13）+ `text/integration/checkpoint_recovery.rs` 2 + `tests/journal_process_lock.rs` 2，doc 0，全绿。
- `cargo test -p prism_world_persist --offline`（默认 feature）：lib **7 passed**（与基线一致）。
- `cargo fmt -p prism_world_persist -- --check`：干净。
- `cargo clippy -p prism_world_persist --features std --all-targets --no-deps --offline -- -D warnings`：只剩既有告警 —— `src/log.rs:116` `explicit_counter_loop` 1 条、`tests/journal_process_lock.rs` `needless_borrow*` 8 条；本模块与两个新测试文件零告警（允许这三条 lint 后 `--lib --tests --all-targets` 全绿）。

**既有测试零改动**：`text/unit/journal_segments_tests.rs`、`text/unit/durable_tests.rs`、`text/unit/durable/*`、`text/integration/*`、`tests/*` 全部未改一个字符，77 条 lib 测试里 64 条是原样通过的。
