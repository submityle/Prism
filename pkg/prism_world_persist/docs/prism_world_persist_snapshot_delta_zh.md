# prism_world_persist 快照增量编码（差分世代）设计

- 版本：`v0.1.0`
- 适用引擎：Prism `0.20.0-dev`（workspace edition 2024）
- 状态：**IMPLEMENTED**（`text/unit/snapshot_delta_tests.rs` 14 项可执行证据 + 既有 77 项 lib 测试全绿）
- 相关文档：`prism_world_persist_design_zh.md`（多代 checkpoint / 清单提交点）、
  `prism_world_persist_scene_segment_zh.md`（场景段）

## 1. 问题与目标

改造前每代 checkpoint 写的是**完整快照**：`WorldState` 越大、保存越频繁，写入字节数
= 世代数 × 全量。写放大的来源不是"内容变多"，而是"没变的内容被重写"。

本切片加入**差分世代**：一代可以只记录「相对某个已提交基代的字段级差量」，读方从
最近的全量代出发、沿差量链重放出目标代。同时保留全量路径（首次写入、链过长、基代
不可用、预算越界后的修复）。

非目标：

- 不改日志（`FileJournal` / `SegmentedJournal`）的格式与语义。
- 不改 `Cargo.toml` / `Cargo.lock` / 其它 crate；不新增 `unsafe`（crate 级
  `#![forbid(unsafe_code)]` 不变）。
- 不做跨代去重 / 内容定义分块（内容寻址与 packfile 属后续方向）。

## 2. 磁盘格式

世代文件按**首 4 字节**区分种类，无需外部索引：

| 首 4 字节 | 含义 | 读方 |
|---|---|---|
| `PWP1` | 完整快照帧（旧格式，v1 起就有） | `codec::decode_snapshot_prefix` |
| `PWDF` | 差量帧（本切片新增） | `snapshot_delta::SnapshotDelta::decode_prefix` |

两者都允许在同世代文件里**追加** `PWS1` 场景段（第二帧，序号必须等于该代覆盖的
`sequence`），CRC/sequence 语义与全量代一致。

### 2.1 `PWDF` 帧

所有整数小端；CRC 为 `hash::checksum32`（CRC-32 IEEE，无表逐位实现，跨平台确定）。

```text
PWDF | version:u8=1 | payload_len:u32le | payload | crc32(payload):u32le
```

帧头 9 字节，尾部 4 字节 CRC 只覆盖 payload；长度不符 = `LengthMismatch`/`TrailingBytes`，
CRC 不符 = `ChecksumMismatch`，因此差量帧**自带完整性**，不依赖任何其它文件即可拒绝截断
与位翻转。

### 2.2 payload

| 偏移 | 字段 | 类型 | 作用 |
|---|---|---|---|
| 0 | `base_generation` | u64 | 差量相对哪一代（必须 `>0` 且 `<` 自身世代号） |
| 8 | `base_sequence` | u64 | 基代覆盖的 sequence；重放时与基代实际 sequence 比对 |
| 16 | `target_sequence` | u64 | 本代覆盖的 sequence（必须 `>= base_sequence`） |
| 24 | `base_state_hash` | u64 | 基代状态的 `hash64(canonical state payload)` |
| 32 | `target_state_hash` | u64 | 本代状态的同一哈希 |
| 40 | `object_count` | u32 | 有变化的对象数 |
| 44.. | `objects[]` | — | `object:u128`、`change_count:u32`、`changes[]` |

`changes[]` 每项为 `field:u64` + `value`（复用快照 codec 的字段编码，含
`OverrideValue::Delete` tag=6，表示基代有、本代没有的字段）。

规范形（保证"同一对状态编码出同一字节串"）：

- 对象按 `PersistentId` 升序，字段按 `FieldId` 升序；
- 未变化的字段**不出现**，`Delete` 只在基代确实有时出现；
- 解码时用 `OverrideDelta::new` 重新校验顺序与重复字段（`InvalidOrdering` /
  `InvalidChange`），因此非规范输入被拒绝而不是被"修好"。

### 2.3 两个哈希的意义

`base_state_hash` 与 `target_state_hash` 让差量**可独立校验**：

1. `replay(&base_state)` 先算传入状态的哈希，不等于 `base_state_hash` 立刻
   `BaseStateMismatch{generation}`——证明"你重放到的基态不是写方差分时用的基态"；
2. 重放后再算哈希，不等于 `target_state_hash` 即 `TargetStateMismatch{generation}`——
   证明结果就是写方编码的那份状态。

哈希覆盖的是**快照体编码**（`codec::encode_state_payload`，不含帧头），而
`WorldState` 是 `BTreeMap<PersistentId, BTreeMap<FieldId, _>>`，编码顺序即迭代顺序，
所以同一个状态永远编码成同一字节串。

## 3. 写路径：何时写差量、何时退回全量

`CheckpointStore::commit` 的顺序（**提交点未变**）：

```text
读 scan_generations + read_manifest          # 上一个已提交代（清单有效且世代文件在）
  → next_generation()
  → incremental_plan(...)                    # 差量字节 + 保留集，或 None(写全量)
  → None 分支才 encode_generation(...)       # 全量字节 + scene 序号校验 + max_bytes
  → create_dir_all
  → prune_keep(&keep)                        # 先裁剪，再写
  → write_atomic(<base>.g<N>, bytes)         # 临时文件 + fsync + rename + fsync 目录
  → write_atomic(<base>.manifest, manifest)  # ← 唯一提交点
```

差量路径**不物化整库编码**：只有确定要写全量代时才调用 `encode_generation`，所以一次增量
保存的 CPU 代价同样从"编码整个 `WorldState`"降到"编码改动字段"；同时差量字节预算的检查
仍发生在 `create_dir_all` 之前。

`incremental_plan` 写差量的条件，任一不满足就写全量：

1. 存在**已提交**世代（清单有效且清单指向的世代文件存在）；
2. 该代的差量链可重建（`reconstruct` 成功，即链上 CRC/长度/序号都自洽）；
3. 当前链长 `delta_links() < max_chain`；
4. 编码后的差量字节 `<= delta_budget.max_bytes()`（**越界直接报错，不回退全量**，
   见 §6）。

基代链损坏（`Ok(Err(..))` 或 `Err(Delta(..))`）时写全量：新文件不依赖旧字节，
这一代同时把链"治好"。真正的 I/O 错误照常上抛。

`max_chain == 0` 表示**禁用差量**，每代全量，行为与改造前一致（保留策略退回两代窗口）。

### 3.1 保留策略（可观察变更）

| 保存模式 | 保留集合 `keep` |
|---|---|
| 写全量代 | `{new} ∪ {previous}`（`RETAINED_GENERATIONS = 2` 的两代窗口） |
| 写差量代 | `chain(base)` ∪ `{new}` ∪ `chain(previous_committed)` |
| `compact` | `{new}` |

即：**已提交链需要的每一代都保留**，链外的旧全量代被裁剪。这使
`checkpoint_saves_rotate_generations_and_retain_the_previous_one` 的断言从
"g1 被裁剪"改为"g1 必须保留"——`g2`/`g3` 是差量，`g1` 是唯一可重放的全量基代。
"两代窗口"这一旧行为由 `a_store_without_deltas_keeps_the_complete_generation_window`
（`max_chain = 0`）继续钉住。

## 4. 读路径：建链、预检、重放

```text
load_at_most(sequence_limit)
  → scan_generations()                     # 目录里有哪些 <base>.g<N>
  → read_manifest()                        # Valid / Missing / Invalid
  → 世代降序：reconstruct(generation, expected_manifest, sequence_limit)
        ├─ 长度/CRC 不符 → CheckpointFallback::LengthMismatch / ChecksumMismatch
        ├─ PWP1 → Full(LoadedGeneration)
        └─ PWDF → reconstruct_delta(...)
  → 首个成功即 LoadedCheckpoint{snapshot, scene, generation, rollback}
  → 全部失败 → NoValidCheckpoint{generation, reason}
```

`reconstruct_delta` 从新到旧建栈（`stack` 的末项是当前待解代）：

1. 链长 `stack.len() > max_chain` → `Err(Delta(ChainTooLong{generations, max}))`；
2. `base_generation == 0` 或 `>= 当前代`，或链内重复出现 → `Ok(Err(DeltaCorrupt))`
   （视为损坏，回退上一代，**不**顺着前向指针跑）；
3. 读基代文件：**缺失** → `Err(Delta(MissingBase{generation}))`（硬错误，直接返回给
   调用方，不静默回退、不返回空库）；其它读失败 → 回退；
4. 累计 `bytes_read`（含最新代文件长）`> max_recovery_bytes` →
   `Err(Delta(RecoveryBytesExceeded))`；
5. 累计 `work`（`1 + Σ(1 + change_count)`）`> max_decode_work` →
   `Err(Delta(DecodeWorkExceeded))`；
6. 遇到 `PWP1` 全量代：要求其 `sequence == delta.base_sequence`，否则 `DeltaCorrupt`；
7. 从最老到最新逐链校验 `delta.base_generation() == 前一环`、`base_sequence == 前一环
   sequence`，再 `delta.replay(&state)`（内含两处哈希校验）；任何不符 → `DeltaCorrupt`；
8. 末态超 `sequence_limit` → `AheadOfJournal`；scene 段序号不符 → `SceneSequenceMismatch`。

四项预算的检查全部在**物化状态之前**，所以越界不会产生半成品世界。

## 5. 提交点与崩溃安全

唯一的提交点是 `<base>.manifest` 的原子 rename；世代文件只是候选，清单不指向它就没有
提交。因此任意时刻断电，恢复看到的要么是旧清单（旧代仍完整），要么是新清单（新代已
`fsync` + rename 完成）。差量不改变这条论证，只增加一类"新代依赖旧代"的关系：

| 中断/损坏点 | 恢复行为 |
|---|---|
| 差量文件写到一半，清单未更新 | 清单仍指向旧代；半截文件不被任何清单引用 → 加载旧代，`rollback = None` |
| 清单已提交，但差量文件随后被截断 | 清单长度/CRC 不符 → 回退上一完整代，`rollback = LengthMismatch`（`skipped_generations = 1`） |
| 清单已提交，差量文件里某字节被翻转 | 清单 CRC 不符 → 回退上一完整代，`rollback = ChecksumMismatch` |
| 基代文件被删除 | `Err(Delta(MissingBase{generation}))`（显式报错，绝不返回空库或旧数据） |
| 链内某代 CRC 坏 | 该代候选作废 → 回退到更早的完整代；链断处不会被"跳过继续拼" |
| 链长超过读取预算 | `Err(Delta(ChainTooLong))`（fail-closed） |

`MissingBase` 之所以是硬错误而不是回退：差量代的语义是"基代 + 差量 = 本代"，基代不见了
就没有任何证据能证明本代内容是什么；回退到更早的完整代会静默地把已提交的新数据丢掉，
与"已提交代不得丢失"直接冲突。

## 6. 四项预算（fail-closed）

| 预算 | 默认值 | 检查位置 | 单位 | 越界结果 |
|---|---|---|---|---|
| 差量字节 | `MAX_DELTA_BYTES = 16 MiB` | **写侧**，`incremental_plan`，`create_dir_all`/裁剪/写文件之前 | 字节 | `DeltaTooLarge{bytes,max}`，目录零写入 |
| 链长 | `MAX_DELTA_CHAIN = 8` | 写侧"到顶就写全量"；读侧 `stack.len()` 守卫 | 环数 | 读侧 `ChainTooLong{generations,max}` |
| 解码 work | `MAX_DELTA_DECODE_WORK = 8 Mi` | 读侧，物化前 | `1 + Σ(1 + change_count)` | `DecodeWorkExceeded{work,max}` |
| 总恢复字节 | `MAX_DELTA_RECOVERY_BYTES = 256 MiB` | 读侧，每读一个世代文件累加 | 字节 | `RecoveryBytesExceeded{bytes,max}` |

差量字节预算**不做"超了就写全量"的降级**：那会把预算变成建议。它和其它三项一样是拒绝
语义，且拒绝发生在任何文件系统写入之前（`create_dir_all` 也在其后），所以"目录零写入"
是可断言的。

链长在两处出现是有意的：写侧超限 → 自动落全量（维持可恢复性），读侧超限 → 拒绝
（不允许用超过配置的资源去恢复）。两者用同一个 `max_chain`，因此"能写出来的链一定能
被读回来"。

## 7. 折叠：`compact` / `rebuild` 与逐字节相同

`compact()`：`load()` 最新可见代 → `encode_generation(snapshot, scene)` → `next_generation()`
→ `prune_keep(&[generation])` → 写世代文件 → 写清单。`rebuild()` = `compact()` 之后用
正常读路径重载一次（`rollback = None`）。

**逐字节相同**的论证：

1. `load()` 返回的快照是**重放结果**：`reconstruct_delta` 要求每一环
   `base_generation`/`base_sequence` 连续，且 `replay` 内的 `target_state_hash` 校验通过，
   所以该状态就是写方当初编码的那份状态，不是"看起来差不多"的状态。
2. `WorldState` 的编码是纯函数（BTreeMap 迭代序 + 小端定长 + 仅值 tag 区分），
   `encode_generation` 对 `(sequence, state)` 不依赖任何历史。
3. `compact` 使用的正是 `commit` 用的同一个 `encode_generation`，且写入的是
   `Snapshot::new(sequence, state)`，与"直接保存同一快照"输入完全相同。

因此 `bytes(compact 的第 N 代) == bytes(直接全量写 same snapshot)`，包括清单里的
`bytes_len` / `bytes_crc32`（只有清单里的 `generation` 字段不同，因为它是世代号）。
证据：`compaction_writes_the_same_bytes_as_a_complete_generation` 用两个目录分别走
差量链 + `compact` 与直接全量，`assert_eq!(fs::read(..), fs::read(..))`。

## 8. 写放大：真实数字

`write_amplification_after_six_generations`：40 个对象 × 6 个字段，每代约 6 个字段变化，
连续保存 6 代，统计**每次实际写入的世代文件字节**（不是最终残留文件）。

| | 总写入字节（6 代） | 第 1 代（首次，全量） | 第 2..6 代每代 |
|---|---|---|---|
| 差量世代 | **7 200** | 4 905 | 459 |
| 每代全量 | **29 430** | 4 905 | 4 905 |
| 比值 | **4.09×** 更少 | 1.00× | **10.7×** 更少 |

即：稳态下每代写入从"整库"降到"改动字段"，总写入量由 `N × 全量` 变成
`1 × 全量 + (N-1) × 差量`。测试同时断言 `delta_sizes[0] == full_sizes[0]`
（首次运行必须退化为全量）与逐代 `delta × 8 < full`，以及上表的精确总字节数
（`7200` / `29430`），作为回归钉。

## 9. 兼容性

- **旧目录**（只有 `PWP1` 全量代、甚至只有 1 代）：`parse_generation` 按首 4 字节走
  `decode_checkpoint_bundle`，与改造前逐字节相同；`a_directory_of_complete_generations_still_restores`
  钉住该路径。
- **新读旧写、旧读新写**：旧读方看到 `PWDF` 会当作未知帧 → `InvalidEncoding`，安全失败
  而非误读；新读方对 `PWP1` 无感。由于引擎未发布，不做双写。
- **清单格式不变**（`PWCM`/v1、40 字节），`bytes_len` / `bytes_crc32` 覆盖该代文件全长
  （含差量帧与可选 `PWS1` 场景帧），因此提交点语义不变。

## 10. 测试矩阵（`text/unit/snapshot_delta_tests.rs`，14 项）

| 用例 | 钉住的性质 |
|---|---|
| `delta_frames_round_trip_and_reject_corruption` | 编码/解码往返、两处哈希、空差量、magic 破坏、CRC 翻转、截断、尾随字节、`base_generation=0`、序号回退 |
| `a_delta_chain_replays_to_the_bytes_of_complete_generations` | g1 全量 + g2/g3 差量 → 恢复结果与"每代全量"的 `encode_snapshot` **逐字节相同** |
| `compaction_writes_the_same_bytes_as_a_complete_generation` | `compact` 产物与直接全量代 `fs::read` 逐字节相同；`rebuild` 重载一致 |
| `write_amplification_after_six_generations` | §8 的真实数字（含首次退化与逐代比值） |
| `the_chain_limit_forces_a_complete_generation` | `max_chain=2` 时第 4 代自动 `PWP1`，第 5 代重新差量 |
| `a_delta_without_its_base_is_a_hard_error` | 删基代 → `Err(Delta(MissingBase{generation:1}))` |
| `a_torn_delta_falls_back_to_the_previous_generation` | 已提交差量截断 → 回退上一代、`LengthMismatch`、状态不丢；未提交半截文件被忽略 |
| `a_corrupted_delta_falls_back_to_the_previous_generation` | 翻转一字节 → 回退上一代、`ChecksumMismatch` |
| `the_delta_byte_budget_rejects_before_anything_is_written` | 预算 = 帧长 − 1 → `DeltaTooLarge{bytes:帧长,max:帧长−1}`，目录条目集合与写入前**完全相同**（无文件、无清单、无 tmp）；预算 = 帧长（含等号）→ 成功且仍是差量 |
| `the_chain_budget_rejects_recovery` | `max_chain=1` → `ChainTooLong{generations:2,max:1}` |
| `the_decode_work_budget_rejects_recovery` | work 预算 = 实际 work − 1 → `DecodeWorkExceeded` |
| `the_recovery_byte_budget_rejects_recovery` | 恢复字节预算 = 实测链字节 − 1 → `RecoveryBytesExceeded` |
| `a_directory_of_complete_generations_still_restores` | 旧格式（仅 `PWP1`）目录可恢复，字节与直接编码一致 |
| `a_store_without_deltas_keeps_the_complete_generation_window` | `max_chain=0` 复现旧两代窗口（g1 被裁剪，g2/g3 保留） |

另有既有 77 项 lib 测试、2 项 `text/integration/checkpoint_recovery.rs`、2 项
`tests/journal_process_lock.rs` 全绿；唯一被修改的既有断言在 §3.1 说明。

## 11. 未完成边界

- 不做差量的**跨代合并**（两个差量合成一个）——`compact` 直接落全量，简单且逐字节可证。
- 不做差量**压缩**（LZ/字典）；当前收益只来自"只写改动字段"。
- 不做**后台/增量 compact 调度**；`compact` 是同步调用，调用方决定时机。
- 场景段在差量代里是**整段追加**（`PWS1` 全量场景），场景内部未做差分。
- 旧读方读到 `PWDF` 会 `InvalidEncoding`（安全失败），未提供降级读。

## 12. 决策点

1. **`max_chain == 0` 语义 = 禁用差量**：给出一个不需要新开关的"退回旧行为"路径，
   也让旧的两代窗口测试继续成立。
2. **差量字节越界不回退全量**：预算是拒绝语义；若回退全量，"预算"会变成"建议"，且
   写放大在最需要设限的场景反而最大。
3. **缺基代是硬错误，链损坏是回退**：前者无证据可重建（必须报错），后者有更早的完整代
   可回退（数据不丢）。两者都用 `Delta`/`CheckpointFallback` 显式暴露。
4. **保留策略按链而非按代**：链是恢复的最小闭包，裁剪掉链上的基代等于制造 `MissingBase`。
5. **差量帧内嵌两处状态哈希**：代价 16 字节/代，换来"基态错"与"结果错"两类失败可区分，
   并让折叠的逐字节相同性质可证（重放结果被哈希钉死）。
