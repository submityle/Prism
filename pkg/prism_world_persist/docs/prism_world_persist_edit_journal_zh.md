# 编辑记录段族（`PWJE`，v0.1.3）

## 1. 选型：为什么是「同构的新段族」

要求是「把编辑记录追加到既有的分段日志（`journal_segments`）**或**新增一个与它同构
的段类型（选一个并在文档里论证）」。本切片选**新增同构段族** `PWJE`
（`src/edit_journal.rs`），三个候选各自的否决理由如下。

### 1.1 候选 A：复用 `journal_segments` 的记录槽（否决）

`SegmentedJournal::append(Transaction)` 的载荷按定义只能是
`Transaction`（`src/types.rs:242`）：一个 `transaction` 由
`Transaction::new(id, actor, clock, sequence, object, delta, inverse)` 构造，而它在
`delta.same_fields(&inverse)` 不成立时直接返回 `DeltaError::InverseFieldMismatch`。
也就是说，**这个槽位的契约是「同一组字段的前像/后像」**。而一条编辑记录要表达的是：

- 一个 undo 单元 id（跨进程必须保留，否则 `rewind` 无法定位单元）；
- 每类 op 自己的两侧载荷（组件槽是「存在/被移除」+ 不透明字节，override 集是整块
  `OVRD` 字节，结构 op 是两侧的 spawn/despawn 集合）；
- 结构性变更（嵌套实例的增删）—— `OverrideDelta` 里根本没有「实体被创建」的表示。

把它们硬塞进 `Transaction` 要么扩展 `OverrideDelta` 的语义（那会同时改变既有 PWJS
文件的解读），要么用一个「假装是字段」的槽位承载任意字节（那就是在既有格式里埋一个
不可解析的黑盒，比新开一个段族糟得多）。**结论：载荷不是 delta，槽位就不能复用。**

### 1.2 候选 B：在 checkpoint bundle 尾部再加一个 `PWE1` 帧（否决）

generation 文件当前的尾部帧切分由
`physics_codec.rs:353 pub(crate) fn split_tail_frames(rest: &[u8]) -> Result<TailFrames, PhysicsSegmentError>`
固定为「scene → physics → prefab，然后要求剩余长度为 0」。加第四个帧要同步改动：
`TailFrames`、`decode_archive_complete`、`ArchiveBundle`、`ArchiveVersions`、
`checkpoint.rs::parse_generation` 的 `GenerationFrame` 映射与三类
`classify_*_failure`、以及 `integrity.rs:1760/1767` 的两处尾部解码。这是一个横切
**既有存档兼容性**的宽 diff，而编辑记录与「某一代的驻留状态」没有绑定关系：它是**跨
代追加**的流（一次撤销可能跨越多代 checkpoint），塞进某一代的尾部正好表达了错误的
生命周期。

### 1.3 候选 C：同构的新段族（采用）

保留的是**框架**而不是**载荷**：

| 复用 | 来源 |
|---|---|
| 32 字节自校验段头（magic + version + index + first_sequence + 保留字 + CRC-32 覆盖前 28 字节） | `journal_segments::segment_header` 的同一布局 |
| 记录帧 `payload_len u32 | sequence u64 | payload | crc32 u32`（CRC 覆盖头+载荷） | `durable::encode_raw_record` **直接调用** |
| 批量帧：成员帧（长度字最高位置 1）+ `PBAT` 提交帧 | `durable::{encode_raw_record, commit_payload, decode_commit, COMMIT_SEQUENCE}` |
| 提交帧语义：count/start/hash 三者全对才发布，否则整批不可见 | 同 `journal_segments` |
| 恢复：只截断最后一个段、截到最后一个完整帧，其余段损坏即 fail-closed | 同 `journal_segments` |
| 版本门：段头 version 只在段边界升级，v1（无提交帧）仍可读 | 同 `journal_segments` 的 `SEGMENT_VERSION_BASE` |

差异只有三处，且都是**必须**的：magic 换成 `PWJE`；每个记录的载荷前多一个
`work u32` 前缀（见 §3）；段文件名为 `<base>.e<N>`。既有 `PWJS` / `PWS2` / `PWH1` /
`PWF1` 的字节一个都没动 —— 因此「没有编辑段时行为不变」是**结构上成立**的，不是靠
测试守住的性质。

## 2. wire 格式

段文件 `<base>.e<N>`：

```
+0   magic "PWJE" (4)
+4   version u32            ; 1 = 无提交帧，2 = 批量帧
+8   index u64              ; 必须等于文件名里的 N
+16  first_sequence u64     ; 本段第一条记录的 sequence
+24  reserved u32 = 0       ; 必须为零，否则 NonZeroReserved 等价错误
+28  crc32 u32              ; 覆盖 [0,28)
= 32 字节
```

记录帧（与 `durable::encode_raw_record` 逐字节相同）：

```
payload_len u32 | sequence u64 | payload | crc32 u32
                   (CRC 覆盖 前 12 字节 + payload)
```

- 普通记录：`payload = work u32 | <编辑记录帧字节>`。
- 批量成员：`payload_len` 的最高位置 1（`BATCH_MEMBER_FLAG`），其余同上。
- 批量提交帧：`sequence = COMMIT_SEQUENCE (u64::MAX)`，
  `payload = "PBAT" | count u32 | start u64 | hash u32`，
  `hash = crc32(按序拼接的成员帧字节，含各自 trailer)`。

`work` 前缀是**落盘的一部分**：三维预算里的 work 维度必须在 reopen 后重新可校验，
而重新解码每条记录来重算 work 会让「打开一个超大日志」变成一次全量解码。把它写在
载荷里使 `open` 只需校验 CRC 与帧形，就能得到 records/bytes/work 三个总计。

## 3. 约定与不变量

1. **sequence 连续**：`end_sequence` 单调 +1；成员帧的 sequence 必须等于
   `start + 已收成员数`，否则 `BatchShapeMismatch`；普通帧必须等于
   `first_sequence + published.len()`，否则 `RecordSequence{index, found, expected}`。
2. **提交才可见**：`scan_segment` 把成员帧攒在 `pending` 里，只有提交帧的
   count/start/hash 三者全对才 `published.extend`；成员后跟普通帧、或提交帧前没有
   成员、或 hash 不符，都是 `BatchShapeMismatch`，且 `valid_end` 不前进。
3. **截断到最后完整帧**：`valid_end` 只在「帧校验通过且已发布」时前移。打开时若
   `valid_end < 文件长度`，最后一个段被 `set_len(valid_end)` 截断并返回
   `EditRecovery { segment_index, truncated_bytes, reason }`；**非最后一段**出现同样
   情况一律 `CorruptSegment { index, reason }`（历史不可重写）。
4. **预算三维 fail-closed**：`check_budget` 固定按
   `Records → Bytes → Work` 检查，在**任何字节写出之前**；`append` 单条、`append_batch`
   整批（整批先算总长与总 work 再一次检查）。被拒时不改文件、不改三个计数、不留
   recovery 记录（`refused_appends_leave_a_clean_journal` 断言这一点）。
5. **打开即校验既有总计**：`open` 之后 `check_existing_budget` 再查一遍三个总计，
   因此用一份更小的预算打开一个既有大日志会显式 `Budget{..}`，而不是在下次 append
   时才炸。
6. **写失败即中毒**：`write_bytes` 在 `sync_all` 失败时回滚 `set_len(active_end)` 并
   置 `poisoned`，此后任何 append 都是 `Poisoned` —— 一个可能已经落了一半的段不允许
   继续追加。

## 4. 与 `prism_scene` 的接线

`prism_world_persist` 不依赖 `prism_scene`（本 crate 零依赖），所以接线是**契约**而
不是类型：

```text
let frame = prism_scene::encode_record(&unit)?;         // PWED 帧
journal.append(EditEntry::new(unit.work(), frame))?;    // 本 crate：原样搬运
let frames = journal.entries()?;                        // 逐条 PWED 帧
let units = prism_scene::decode_records(&concat(frames), budget)?;
let restored = prism_scene::replay(&baseline, &units)?;
```

本 crate 不解析 `PWED`：编辑记录的版本门、唯一性与语义都属于 `prism_scene`。这条
边界让两层各自的版本可以独立演进（`PWJE` 2 与 `PWED` 1 无关）。

## 5. 真实数字（`cargo test -p prism_world_persist --features std --offline`）

- 单元测试 **178 passed / 0 failed**（基线 158 ⇒ **+20**，全部来自
  `text/unit/edit_journal.rs`）；`text/integration/checkpoint_recovery.rs` 2 项、
  `tests/journal_process_lock.rs` 2 项不变；默认 feature 7 项不变。
- 新建段 = **32 字节**（只有段头）；一条 `work=1`、载荷 1 字节的记录 =
  `12 + 4 + 1 + 4 = 21` 字节；批量 2 条 + 提交帧 = `2*21 + 12 + 20 + 4 = 78` 字节。
- 半批（2 个成员帧、无提交帧）打开后 `recovery.reason == UnpublishedBatch`，文件被
  截回边界，`entries()` 只剩提交帧之前的记录。
- 预算各减一：`max_records = 1` 时第二条 `Budget{kind: Records, limit: 1, requested: 2}`；
  `max_bytes` 减一同样被拒且 `fixture.len(0)` 不变；`max_work = 4` 时第三条被
  `Budget{kind: Work}` 拒，段头 version 仍是 `EDIT_VERSION_BASE`（证明连段头升级都没
  发生）。
- 两遍逐位相同：两个不同目录里跑同一串 append，段文件字节相等。

## 6. 边界与未完成

- 不做段轮换 / pruning：`EditJournal` 只追加到一个活跃段，段数上限
  `MAX_EDIT_SEGMENTS` 只是「打开时拒绝异常目录」的护栏；滚动策略留给下一片
  （`journal_segments` 已有 `SegmentLimits::with_rolling`，但编辑记录的保留策略应
  由编辑语义决定 —— 一个单元被 undo 掉之后它的记录仍然必须留下来才能重放）。
- 不做跨 crate 的集成测试：`prism_world_persist` 加 `prism_scene` 的 dev-dependency
  会把编辑记录的线格式固化进持久层，正是 §4 刻意避免的耦合；接线由两边的单元测试各
  自守住（`recorded_units_bridges_the_live_journal` + `frame_layout_is_shared_with_the_durable_journal`）。
- 打开时的恢复只处理「尾部损坏」；中间段的位翻转一律 `CorruptSegment`，不尝试跳读。
