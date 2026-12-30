# prism_world_persist 世界持久化设计（checkpoint + 增量日志）

- 版本：`v0.1.0`
- 适用引擎：Prism `0.20.0-dev`（workspace edition 2024）
- 状态：**SHIPPED**（已实现并通过 `text/unit` 与 `text/integration` 测试）
- 相关规范：`docs/CODE_RULES.md` §5.1 / §5.2 / §7.1 / §7.4 / §8.3 / §12

## 1. 范围与非目标

范围：`prism_world_persist` 的崩溃安全与恢复语义——世界 override 事务日志（`FileJournal`）、
单代快照（`SnapshotStore`），以及本切片新增的多代 checkpoint（`CheckpointStore`、
`CheckpointedWorld`）。

非目标（本切片明确不做）：

- 不截断 / 压缩日志前缀（`AppendOnlyLog::next_sequence` 仍恒等于 `entries.len()`）。
  日志压缩与归档属后续切片（原方向 C）。
- 不改 `pkg/prism_world/**`、`pkg/prism_world_runtime/**` 与其它 crate，不触碰 `Cargo.lock`。
- 不新增 `unsafe`：crate 级 `#![forbid(unsafe_code)]` 保持不变，文件 / rename / fsync 全走
  安全 API。

## 2. 改前的真实缺口（证据）

改造前的 `SnapshotStore` 是**无状态单代**写入器（`src/durable.rs:683-713`）：

1. 只有一个快照文件：`encode → 兄弟临时文件 create_new → flush → sync_all → rename → sync 父目录`。
2. `load` 直接 `fs::read` + `decode_snapshot`；文件半截或损坏时只有 `SnapshotError::Codec`/`Io`，
   **没有"回退到上一代"的路径**，即单个坏字节 = 整库不可恢复。
3. 快照与日志之间**没有持久关联**：快照不记录"覆盖到第几个 sequence"，`FileJournal` 每个进程
   都从 sequence 0 重放整段日志，恢复代价随日志线性增长。
4. 没有世代保留 / 轮换概念，因此"写快照时崩溃"最坏情况只能靠调用方自己备份。

## 3. 磁盘格式

所有整数为小端；CRC 均为 `hash::checksum32`（CRC-32 IEEE，无表逐位实现，跨平台确定）。

### 3.1 日志（`FileJournal`，版本 2，既有格式）

| 区域 | 偏移 | 长度 | 字段 |
|---|---|---|---|
| 文件头 | 0 | 4 | magic `"PWRJ"` |
| 文件头 | 4 | 4 | version `u32` = 2 |
| 记录头 | +0 | 4 | payload 长度 `u32`（≤ `MAX_RECORD_PAYLOAD` = 16 MiB） |
| 记录头 | +4 | 8 | sequence `u64` |
| 记录体 | +12 | n | `encode_transaction` 载荷 |
| 记录尾 | +12+n | 4 | CRC-32（覆盖记录头 + 记录体） |

批量提交是"单记录 + 内嵌提交帧"：载荷 20 字节 `"PBAT" | count u32 | start u64 | hash u32`，
尾部 `sequence = COMMIT_SEQUENCE (u64::MAX)`，恢复时按帧校验整批（`MAX_JOURNAL_BATCH_TRANSACTIONS`
= 65 536，`MAX_JOURNAL_BATCH_BYTES` = 64 MiB）。

### 3.2 快照载荷（codec，kind = 4）

`"PWP1" | kind u8 | payload_len u32 | payload | crc32 u32`，snapshot payload =
`sequence u64 | WorldState`。世代文件里存的就是这一整帧，因此新一代 checkpoint 仍可被
`decode_snapshot` 单独读取。

### 3.3 checkpoint 世代与清单（本次新增）

base 文件本身**不创建**；命名规则：

- 世代文件：`<base>.g<N>`（`N` 为十进制世代号，从 1 开始）
- 清单文件：`<base>.manifest`（固定 40 字节，原子替换）

清单字段表（`CheckpointManifest::encode`）：

| 偏移 | 长度 | 字段 | 说明 |
|---|---|---|---|
| 0 | 4 | magic `"PWCM"` | 拒绝任何非本格式文件 |
| 4 | 4 | version `u32` = 1 | 未来演进用；未知版本按无效处理 |
| 8 | 8 | generation `u64` | 本次提交的世代号 |
| 16 | 8 | sequence `u64` | 快照覆盖到的"下一个 sequence"（与 `Snapshot::sequence` 一致） |
| 24 | 8 | snapshot_len `u64` | 世代文件字节数 |
| 32 | 4 | snapshot_crc32 `u32` | 覆盖**整个世代文件**字节 |
| 36 | 4 | manifest_crc32 `u32` | 覆盖前 36 字节，防清单自身损坏 |

世代号升序单调：`next_generation = max(manifest.generation, max(扫描到的世代)) + 1`，
`u64` 溢出返回 `CheckpointError::GenerationExhausted`（fail closed）。

保留窗口 `RETAINED_GENERATIONS = 2`：`prune_before(generation)` 在写新世代**之前**删除
`< generation - 1` 的世代，因此任何一个时刻磁盘上都至少存在"当前代 + 上一代"两代可回退。

## 4. 写入路径与原子性

`CheckpointStore::save(snapshot)` 的顺序（任何一步失败都不破坏已提交代）：

1. `encode_snapshot` → 得到整帧字节。
2. **预算检查**：`len > max_bytes` → `SnapshotTooLarge{bytes, max}`，此时**未写任何字节**
   （预算检查在 `create_dir_all` 之前完成）。
3. `create_dir_all(parent)`：允许首次运行直接保存到不存在的目录。
4. `prune_before(new_generation)`：只删窗口外世代；失败 → 拒绝保存，当前 checkpoint 仍有效
   （"失败可回滚"由 `prune` 先于写入保证）。
5. `write_atomic(<base>.g<N>, frame)`：临时文件 `.…tmp-<pid>-<n>`（`create_new`）→ `write_all`
   → `flush` → `sync_all` → `rename` → `sync` 父目录；任何失败删除临时文件。
6. `write_atomic(<base>.manifest, manifest)`：同样临时文件 + rename + 目录 sync。

提交点是清单的 rename：**清单之前的任何崩溃都等价于"这次保存没发生"**，而清单之后的崩溃
一定有一套完整世代。写入路径零额外复制：帧字节只产生一次，`write_all` 直接落盘。

## 5. 恢复算法（`CheckpointStore::load_at_most(sequence_limit)`）

1. `scan_generations()`：只接受严格形如 `<base>.g<digits>` 的名字，因此崩溃残留的
   `.…tmp-<pid>-<n>` **永远不会被误认为世代**。
2. `read_manifest()` → `Valid(manifest)` / `Missing` / `Invalid`。
   - `Missing` 且无任何世代 → `Ok(None)`（真正的首次运行）。
   - `Missing` 但有世代 → 从最大世代开始扫描，回退原因 `MissingManifest`。
   - `Invalid` 且无世代 → `Err(NoValidCheckpoint{InvalidManifest})`（产物存在但不可用 **不是**
     首次运行，禁止静默空库）。
3. 候选世代按降序逐个 `read_generation`：长度校验 → CRC 校验 → `decode_snapshot` →
   sequence 与清单一致 → `snapshot.sequence() <= sequence_limit`。
4. 第一个通过者胜出；跳过的代数计入 `CheckpointRollback::skipped_generations`。
5. 全部失败 → `Err(NoValidCheckpoint{generation, reason})`。

`CheckpointedWorld::open_with_budget` 在恢复前先取 `journal.cursor()` 的 end 作为
`sequence_limit`，因此「checkpoint 领先于被回滚的日志」会被判为 `AheadOfJournal` 并回退到
更旧的一代，而不是凭 checkpoint 声称日志里已不存在的记录。

## 6. 预算 fail-closed

| 预算 | 常量 / API | 边界 | 拒绝后果 |
|---|---|---|---|
| 单代字节 | `MAX_CHECKPOINT_BYTES` = 64 MiB，`CheckpointStore::with_max_bytes` | `len == max` 接受，`len == max + 1` 拒绝 | `SnapshotTooLarge`，磁盘零写入 |
| 恢复尾部事务数 | `MAX_RECOVERY_TAIL_TRANSACTIONS` = 1 048 576，`RecoveryBudget::new` | `tail == max` 接受，`tail == max + 1` 拒绝 | `TailBudgetExceeded{tail, max}`，日志 / 清单 / 世代字节不变（预算在 `Timeline::replay` 之前判定） |
| 世代号 | `u64` | `u64::MAX` 后再存拒绝 | `GenerationExhausted` |

## 7. 确定性

- 同输入同输出：`scan_generations` 排序、候选降序遍历、`AppendOnlyLog` 按 sequence 重放、
  `WorldState` 是 `BTreeMap`，全部无哈希随机化、无时间戳、无并行。
- 测试断言"同一磁盘状态连续 `open` 两次得到逐字节相同的 `encode_snapshot` 结果"，并等于
  从空快照做的全量 replay。

## 8. 测试证据（`text/unit/checkpoint_tests.rs`，15 个）

| 测试 | 覆盖点 | 断言结论 |
|---|---|---|
| `checkpoint_replays_only_the_journal_tail_after_reopen` | 正常 checkpoint + 增量 | 只重放尾部 2 条，状态等于全量 replay，日志字节未变 |
| `checkpoint_saves_rotate_generations_and_retain_the_previous_one` | 世代轮换 / 保留窗口 | 3 代后只剩 g2、g3，无 tmp 残留，load 取 g3 |
| `every_truncation_of_the_current_generation_falls_back_to_the_previous_one` | 世代文件逐字节截断（0..len 穷举） | 全部回退到 g1、`LengthMismatch`、状态等于 seq=2 |
| `every_single_bit_flip_in_the_current_generation_falls_back_to_the_previous_one` | 世代文件逐字节 × 8 bit 翻位（穷举） | 全部 `ChecksumMismatch` 回退，无解码穿透 |
| `every_truncation_and_flip_of_the_manifest_falls_back_to_the_newest_generation` | 清单 0..40 截断 + 逐字节翻位 | 全部 `InvalidManifest`，仍取到最新完整代 g2 |
| `a_manifest_pointing_at_a_missing_generation_falls_back_to_the_previous_one` | 清单指向已丢失世代 | `MissingSnapshot` 回退 g1 |
| `an_interrupted_save_between_generation_and_manifest_keeps_the_previous_commit` | 崩溃点：世代 rename 完成、清单未 rename（含孤儿 tmp） | 世代被忽略，世界仍恢复到全部 4 条确认写入 |
| `a_checkpoint_ahead_of_a_rolled_back_journal_falls_back_to_an_older_generation` | 崩溃点：日志尾部丢失而 checkpoint 已推进 | `AheadOfJournal` 回退 g1，replay 0 条，状态落在 seq=2 |
| `unreadable_checkpoint_artifacts_are_reported_instead_of_a_silent_empty_world` | 产物全不可用（含清单缺失） | `NoValidCheckpoint`（`LengthMismatch` / `MissingManifest`），非空库，产物字节未变 |
| `generation_byte_budget_accepts_exactly_and_rejects_one_byte_less_without_writing` | 字节预算 N / N-1 | N 接受；N-1 拒绝且目录为空 |
| `recovery_tail_budget_accepts_exactly_and_rejects_one_less_without_touching_disk` | 尾部预算 N / N-1 | N 接受；N-1 拒绝且日志 / 清单 / 世代字节全等 |
| `recovery_is_deterministic_across_repeated_opens_and_matches_full_replay` | 确定性 | 两次 `encode_snapshot` 逐字节相同，且等于全量 replay |
| `journal_truncation_never_silently_drops_confirmed_writes` | 日志在任意字节被截断（0..len 穷举） | 每个 cut 要么恢复到"日志仍持有的全部记录"，要么 fail-closed（`NoValidCheckpoint` / `TruncatedHeader`）；两者都出现，说明扫描覆盖了分界 |
| `checkpoint_of_an_empty_journal_round_trips_at_sequence_zero` | 空库边界 | seq=0 的 checkpoint 可回读，状态为空 |
| `checkpoint_creates_a_missing_parent_directory` | 首次运行 | 目录缺失时 save 自动建目录并可 load |

外部消费者视角（`text/integration/checkpoint_recovery.rs`，2 个，只 import `pub` API）：

| 测试 | 覆盖点 | 断言结论 |
|---|---|---|
| `an_external_consumer_resumes_from_a_checkpoint_plus_the_journal_tail` | 应用层 `open → append → checkpoint → append → 重开` | 用 g1 + 2 条尾部，`base_sequence`=3、`replayed_transactions`=2、无回退，状态等于独立全量 replay |
| `a_damaged_newest_generation_falls_back_from_outside_the_crate` | 外部按文档约定截断最新世代 8 字节 | 回退 g1、`LengthMismatch`、`skipped_generations`=1，状态等于独立全量 replay |

真实执行（`cargo test -p prism_world_persist --features std --offline`）：

- `lib` 单测：**38 passed / 0 failed**（改前基线 23；新增 15 个 checkpoint 测试）
- `text/integration/checkpoint_recovery.rs`：2 passed / 0 failed
- `tests/journal_process_lock.rs`：2 passed / 0 failed
- 默认 features（无 `std`，durable 与 checkpoint 不编译）：**7 passed / 0 failed**（改前 7）

## 9. 多维质量评估（§12）

| 维度 | 现状 | 依据 / 取舍 |
|---|---|---|
| 性能 | 满足（写入路径零额外复制；`save` 只有一次帧编码 + 一次顺序写；`load` 最多读 2 个世代文件） | 未做批量世代写入合并，因为一次 `save` 只产生一份帧；`sync` 次数为 2（世代 + 清单），与单代实现相同 |
| 效果 | 满足（崩溃后恢复结论唯一且等于"上一个完整状态"；确定性逐字节可复现） | 15 个真实文件系统测试，含穷举截断 / 翻位 |
| 易用性 | 满足（`CheckpointedWorld::open` 一行拿到恢复好的世界；`CheckpointReport` 说明用了哪一代、回退原因、重放条数） | 默认预算 `RecoveryBudget::default()` = `MAX_RECOVERY_TAIL_TRANSACTIONS` |
| 易维护性 | 满足（checkpoint 独立模块、单职责；测试全部收口 `text/unit`；`#![forbid(unsafe_code)]`） | 本切片顺带把 `src/tests.rs`、`src/durable_tests.rs`、`src/durable/{test_support,journal_fault_tests}.rs` 迁到 `text/unit/`（§8.3） |
| 易拓展性 | 部分（清单带 version 字段，可加字段而不用改世代文件名） | 固定 40 字节意味着加字段需 version 2 + 兼容读；当前只实现 v1 |
| 易迭代性 | 满足（新能力不改既有 `FileJournal` / `SnapshotStore` 语义，两者保持可用） | `SnapshotStore` 仍在，checkpoint 是叠加层 |
| 健壮性 | 满足（`Result` 全覆盖；无静默吞错，唯一的 `let _ =` 是清理临时文件 / 清理测试目录且带注释；恢复全失败 fail-closed） | §7.1 / §7.4 |
| 安全 | 满足（零 `unsafe`；输入全部按"长度 + CRC + 魔数 + 版本"校验后才解码；无新增依赖） | §7.2 / §9.2 |

关键取舍：

1. **不做日志前缀截断**（牺牲"日志无限增长"这一维），换取既有 `AppendOnlyLog` 的 sequence
   语义、全部既有测试与 `src/log.rs` 的稳定；恢复开销已由 checkpoint 控制（只重放尾部）。
2. **保留 2 代而非 N 代**：只保证"上一代可回退"，代价是磁盘占用约 2× 单代；更多代对
   "写崩溃"场景没有额外收益（失败者一定是最新一代）。
3. **清单先 prune 再写**：让"预算/清理失败"发生在不可逆写入之前，把失败模式收敛为"这次保存
   没发生"，而不是"旧的被删了新的没写成"。
4. **旧世代没有清单也照样可读**（`expected = None` 时跳过长度 / CRC / sequence 校验，只靠
   `decode_snapshot` 自身校验）：换来的能力是"清单丢失也能救回来"，代价是这一路径的完整性弱于
   清单路径（仍受帧 CRC 保护）。

已知未覆盖项：

- 日志前缀压缩 / 归档（原方向 C）：`AppendOnlyLog` 无 base sequence 概念，属独立切片，
  状态 `PLANNED`。
- 清单 v2（可扩展字段）：当前固定 40 字节，状态 `PLANNED`。
- 跨进程 checkpoint 并发写没有锁（`FileJournal` 有排他锁，`CheckpointStore` 依赖调用方串行）；
  状态 `PLANNED`，需要时复用 `FileJournal` 的 `try_lock` 语义。

## 10. 决策点（供 reviewer 复核）

1. 世代文件命名 `<base>.g<N>` + 清单 `<base>.manifest`，而不是"目录 + 索引文件"：少一层目录
   句柄，`rename` 与目录 `sync` 都在同一个父目录内完成。
2. `scan_generations` 严格匹配 `<base>.g<digits>`：这是"孤儿临时文件永不成为世代"的唯一依据。
3. `Missing` 清单 + 无世代 = 首次运行（`Ok(None)`）；`Invalid` 清单 + 无世代 = 错误。区分
   "没有产物"与"产物坏掉"，避免静默空库。
4. `save` 主动 `create_dir_all(parent)`：首次运行不需要调用方预建目录；因为发生在预算检查
   之后，预算拒绝仍然零写入。

## 11. 未完成边界

- 根 `tests/journal_process_lock.rs` 仍留在顶层 `tests/`（§8 要求迁到 `text/integration/`）；
  该目录不在本切片写集内，且其 `#[test]` 属既有代码，保持原样。
- `cargo clippy --all-targets -- -D warnings` 仍会在两处**既有**代码上报错（`--lib --test checkpoint_recovery`
  在同参数下零告警），均与本次改动无关：
  - `src/log.rs:100` `clippy::explicit_counter_loop`（`AppendOnlyLog::append` 内 `next_sequence`
    计数器；修它会改动日志核心逻辑，不在本切片范围）
  - `tests/journal_process_lock.rs` 多处 `clippy::needless_borrow` / `needless_borrows_for_generic_args`
    （该文件不在写集内）
- crate 版本仍是 `0.1.0`，未继承 workspace 版本（§9.1）；属 crate 元数据治理，不在本切片。
