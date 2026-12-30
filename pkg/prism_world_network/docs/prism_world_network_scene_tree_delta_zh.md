# 世界网络层场景树增量复制（`scene_tree_delta`）

本文件记录 `pkg/prism_world_network/src/scene_tree_delta.rs` 的线上格式、增量语义、
版本门、分片组装、预算与失败矩阵，以及与驻留增量复制（`residency_delta`）共用的
骨架 `delta_common.rs` 的提取边界。

实现只依赖 `alloc` 与 `prism_world_persist` 的编解码，不引入新 crate，保持
`no_std`（`default = []`）可编译；`#![forbid(unsafe_code)]` 不变。

## 1. 模型

场景树复制的状态是「树身份 + 每树实例集合 + 每实例的组件值与变体」：

| 层 | 类型 | 规范化键 |
| --- | --- | --- |
| 树 | `SceneTreeEntry { key, instances }` | `SceneTreeKey { template: TemplateId, id }`（先 template 后 id 升序） |
| 实例 | `InstanceState { local, components, variant }` | `LocalInstanceId(u64)`，每树内严格升序 |
| 组件值 | `OverrideDelta`（`prism_world_persist`） | `FieldId` 升序，由 `OverrideDelta::new` 保证 |
| 变体 | `InstanceVariantState { persistent: Option<PersistentId>, tier: u8 }` | `tier <= MAX_INSTANCE_TIER`（3） |

`InstanceVariantState` 是 `prism_world_persist::InstanceVariant` 的线上可验证镜像：构造时
即拒绝 `tier > 3`（`SceneSegmentError::InvalidTier`），`InstanceState`/`ComponentUpdate`/
`InstanceAddition` 的构造还拒绝含 `OverrideValue::Delete` 墓碑的 `OverrideDelta`
（`SceneSegmentError::DeleteOverride`）。`InstanceState::to_variant()` 在需要时转回持久层类型。

网络层不依赖 `prism_scene`（会形成 crate 环），只镜像持久层的值类型。

## 2. 线上格式

### 2.1 分片帧（kind = 1）

固定 38 字节头 + 变长 payload + 4 字节尾校验，全部小端；与驻留帧同构，只是 magic 不同：

| 偏移 | 字节 | 字段 | 说明 |
| --- | --- | --- | --- |
| 0 | 4 | `magic` | `b"PWT1"` |
| 4 | 1 | `protocol_version` | 当前 1 |
| 5 | 1 | `kind` | 1 = 差分分片；2 = 全量重同步请求 |
| 6 | 8 | `base_version` | 差分适用的客户端版本；0 表示全量快照 |
| 14 | 8 | `target_version` | 应用后的版本，必须 `> base_version`（相等即 `InvalidVersionSpan`） |
| 22 | 2 | `chunk_total` | 本次消息的分片总数，`1..=64` |
| 24 | 2 | `chunk_index` | 本片序号，1 基，`1..=chunk_total` |
| 26 | 4 | `body_bytes` | 重组后 body 总字节数（每片携带，用于前置校验） |
| 30 | 4 | `body_checksum` | 重组后 body 的 CRC-32（复用 `prism_world_persist::checksum32`） |
| 34 | 4 | `chunk_len` | 本片 payload 字节数，必须等于帧长 − 42 |
| 38 | n | `payload` | body 的一个连续切片 |
| 38+n | 4 | `frame_checksum` | 覆盖 `[0, len-4)` 的 CRC-32 |

空 body 也至少产生 1 片（`chunk_total = 1`, `chunk_len = 0`），所以「无变化」与「无消息」
不混淆。`base_version = 0` 是合法全量快照，接收端先清空再装载。

### 2.2 重同步请求（kind = 2）

固定 18 字节：`magic(4) | version(1) | kind = 2 (1) | have_version(8) | frame_checksum(4)`。
它只有「我已持有到 `have_version`」这一个语义，接收端据此决定补差分还是发全量。

### 2.3 body 布局

body 先放 6 个 `u16` 计数（各段记录条数），再按同一段序拼接记录，每条记录以 1 字节
显式 tag 开头：

| 段序 | 计数 | tag | 记录布局（字节） |
| --- | --- | --- | --- |
| 1 | `tree_additions` | `TreeAdd = 1` | `tree(24)` → 25 |
| 2 | `tree_removals` | `TreeRemove = 2` | `tree(24)` → 25 |
| 3 | `instance_additions` | `InstanceAdd = 3` | `tree(24) + local(8) + variant(2 或 18) + components(4 + n)` |
| 4 | `instance_removals` | `InstanceRemove = 4` | `tree(24) + local(8)` → 33 |
| 5 | `component_updates` | `ComponentUpdate = 5` | `tree(24) + local(8) + components(4 + n)` → 37 + n |
| 6 | `variant_updates` | `VariantUpdate = 6` | `tree(24) + local(8) + variant(2 或 18)` → 35 或 51 |

变体编码：1 字节 present 标志（0/1），present 时 16 字节 `u128` persistent id，随后
1 字节 tier。组件编码：`u32` 长度 + `prism_world_persist::encode_delta` 的字节，长度
前缀让解码能跳过未知内容而不依赖段尾推断。

tag 与段序一致，因此解码器在逐段读记录时校验 tag：段内出现别的 tag 即
`InvalidOpTag { section, tag }`，`section` 用的是段名（如 `"variant_updates"`）。

## 3. 增量语义

`SceneTreeDelta::between(&from, &to)` 逐键比较，产出四类可区分的变化：

| 变化 | 归属 | tag | 计数口径 |
| --- | --- | --- | --- |
| 新增树 | `tree_additions` | 1 | `tree_count()` |
| 删除树 | `tree_removals` | 2 | `tree_count()` |
| 新增实例 | `instance_additions` | 3 | `instance_count()`、`component_count()`、`variant_count()` |
| 删除实例 | `instance_removals` | 4 | `instance_count()` |
| 组件值变化 | `component_updates` | 5 | `instance_count()`、`component_count()`（仅当非空） |
| 变体切换 | `variant_updates` | 6 | `instance_count()`、`variant_count()` |

关键约束：**未变化的实例不上线**。`touched_instances()` 返回被任何记录触及的实例引用集合，
它是「线上实例数 = 变化实例数」这条断言的判据；`op_count() = tree_count() + instance_count()`
用于幂等回放的收敛判断。

只改一个实例的一个组件字段时，body 只有 12 字节计数 + 1 条 `ComponentUpdate` 记录，
实测 83 字节（同一状态的全量快照 9807 字节，约 118 倍差距）。

## 4. 规范化与校验

`SceneTreeDelta::new` 会先对 6 个段各自排序再走 `assemble`；`assemble`（以及 `decode_body`）
**不排序**，只做校验，因此线上非规范顺序一定被拒：

- 每段严格升序：相等 → `DuplicateKey(key)`，逆序 → `NotCanonical(key)`；
- `tree_additions ∩ tree_removals` 非空 → `ConflictingKey`；
- `instance_additions`/`instance_removals` 与 `component_updates`/`variant_updates`
  的交集非空 → `ConflictingKey`（同一实例不能既新增又改）；
- 版本跨度非法 → `InvalidVersionSpan { base, target }`。

`SceneTreeListKey` 统一了树键与实例键的报错形态（`Tree(..)` / `Instance { tree, local }`）。

## 5. 版本门

`SceneTreeState::gate(&delta)` 复用与驻留一致的判定函数 `delta_common::gate_decision`：

| 条件 | 结果 |
| --- | --- |
| `current == target` | `AlreadyCurrent` |
| `base == 0` 且 `current < target` | `Apply`（全量快照） |
| `base != 0` 且 `current == base` | `Apply` |
| `base == 0` 且 `current >= target` | `Stale` |
| `base != 0` 且 `current < base` | `RequiresFullResync(BehindBase)` |
| `base != 0` 且 `current > target` | `Stale` |
| `base != 0` 且 `base < current < target` | `RequiresFullResync(CrossGeneration)` |

`SceneTreeApplyOutcome` 把四种结果显式外化：`Applied { from, to, changed }`、
`AlreadyCurrent { version }`、`Stale { current, target }`、
`ResyncRequired { current, base, target, cause }`。

## 6. 分片组装与 fail-closed 矩阵

`SceneTreeChunkAssembler` 内部是 `delta_common::ChunkBuffer`（与驻留同一份实现）：

| 输入 | 行为 |
| --- | --- |
| 首片 | 确定 `ChunkHeaderKey { base, target, total, body_bytes, body_checksum }` |
| 乱序 | 正常接收，`NeedMore { received, total, missing }` |
| 重复且 payload 同字节 | 忽略，`Duplicate { index }`，已收状态不变 |
| 同一 index 异字节 | `ConflictingChunk(index)` |
| 片头任一项与前片不同 | `ChunkHeaderMismatch { field }`，`field` 为 `base_version`/`target_version`/`chunk_total`/`body_bytes`/`body_checksum` |
| 缺口 | `missing()` 精确列出缺的片号（1 基，升序） |
| 收齐但字节数不符 | `BodyLengthMismatch { expected, actual }` |
| 收齐但 body CRC 不符 | `BodyChecksumMismatch { expected, actual }` |
| body 尾部有多余字节 | `InvalidLength` |
| body 内部被截断 | `UnexpectedEof` |
| 分片序号越界 / 总片数非法 | `InvalidChunkIndex { index, total }` / `InvalidChunkCount(total)` |
| 帧总长与 `chunk_len` 不一致 | `InvalidLength` |
| 帧尾 CRC 不符 | `ChunkChecksumMismatch { expected, actual }` |
| magic / 版本 / kind 不符 | `InvalidMagic` / `UnsupportedVersion` / `UnsupportedKind` |

单 bit 翻转穷举测试覆盖整帧 `frame.len() * 8` 个翻转位，全部 `Err`，且失败后接收端状态
仍是「没有半棵树」。

## 7. 预算

`SceneTreeBudget` 有四个维度，任一为 0 或超限都 fail-closed：

| 维度 | 含义 | 默认 |
| --- | --- | --- |
| `max_message_bytes` | 单帧总线长（含 42 字节开销） | 64 KiB |
| `max_trees` | 一次差分的树变更数（增 + 删） | 512 |
| `max_instances` | 一次差分的实例记录数（增 + 删 + 组件 + 变体） | 8192 |
| `max_chunks` | 一次差分的分片数上限（且硬顶 64） | 64 |

`validate()` 先查四维非零（`EmptyBudget(kind)`），再查 `max_message_bytes > 42`
（`MessageTooSmall { limit, minimum = 43 }`）；`check_counts()` 查树/实例；`encode_frames`
在切分后查分片数（`BudgetExceeded { Chunks, limit, requested }`）与每帧字节数
（`MessageTooLarge { bytes, limit }`）。`TRANSPORT_CEILING` 用 wire 的
`MAX_TRANSPORT_PAYLOAD` 作为帧上限。

## 8. 幂等与原子应用

- **绝对赋值**：所有段都是「把该键设成这个值」而不是相对增减。同一帧重复应用时，
  版本门先返回 `AlreadyCurrent { version }`，状态逐字节不变；即便绕过版本门重放记录，
  结果仍与首次应用后的状态相同，`SceneTreeDelta::between(&after, &after)` 为空
  （`is_empty()`），因此重复投递不会累积。
- **原子性**：`apply` 先 `gate`，再对克隆状态依次应用 删树 → 加树 → 加实例 → 删实例 →
  组件更新 → 变体更新，全部成功后才 `core::mem::swap` 回原状态；任一步出错（未知树、
  重复树、未知实例等）直接返回 `Err`，原状态字节不变，不会留下半棵树。
- 全量快照（`base = 0`）先在克隆上清空再装载，失败同样不影响原状态。

## 9. 公共骨架 `delta_common.rs` 的提取边界

提取进 `delta_common` 的（协议无关、字节级）：

- 38 字节分片头 + 4 字节尾校验的 `encode_chunk`/`decode_frame`，18 字节重同步请求；
- `ChunkBuffer`：片头一致性、重复、冲突、字节数/CRC 校验、`missing()`；
- `gate_decision` 版本门判定与 `ResyncReason`；
- `ByteReader`（`take/u8/u16/u32/u64/u128/i64/finish`）与 `put_*`/`put_tree_key`/`read_tree_key`；
- 常量 `CHUNK_HEADER_BYTES = 38`、`CHUNK_TRAILER_BYTES = 4`、`CHUNK_FRAME_OVERHEAD = 42`、
  `RESYNC_REQUEST_BYTES = 18`、`TREE_KEY_BYTES = 24`。

留在各协议内的（语义不同、不该合并）：

- body 布局与段序（驻留 6 段是 sector/tree/binding/variant，场景树 6 段是 tree/instance/组件/变体）；
- 预算维度（驻留 5 维含 sector/binding，场景树 4 维含 chunks）；
- 对外错误枚举与 `ApplyOutcome`（两套公开 API 各自稳定，通过
  `impl From<DeltaFrameError>` 一行映射，不共享公开类型）；
- 规范化规则（驻留按 sector/tree 顺序，场景树另有「新增与更新互斥」这类业务约束）。

理由：这些正是两个协议真正不同的部分；共享它们会强迫其中一个迁就另一个的公开类型，
而字节骨架、分片簿记和版本门是完全同构的，合并后两份实现的分片语义不会再漂移。
`sector` 顺序检查、驻留 body 编解码仍留在 `residency_delta.rs`。

## 10. 实测数字（测试中硬编码为断言）

| 场景 | body 字节 | 帧字节 / 分片 |
| --- | --- | --- |
| 小（1 树 / 2 实例，全量） | 199 | 单帧 241 |
| 中（3 树 / 8 实例） | 2031 | 7 片（容量 291）；3 片（容量 678） |
| 边界（6 树 / 32 实例 × 6） | 15714 | 47 片（容量 335，`body/47 + 1`） |
| 增量（120 实例中改 1 个组件） | 83 | `touched_instances().len() == 1` |
| 同一状态的全量快照 | 9807 | 约 118 倍 |

`cargo test -p prism_world_network --offline` 共 **78 项通过**，其中本模块新增 23 项：
`three_scales_round_trip_with_exact_byte_counts`、`full_snapshot_replaces_a_populated_receiver`、
`forty_seven_chunks_complete_in_reverse_order`、`duplicate_chunks_are_ignored_and_conflicting_chunks_rejected`、
`chunk_header_disagreement_names_the_field`、`gaps_report_exactly_the_missing_chunk_indexes`、
`every_single_bit_flip_is_rejected`、`seeded_byte_mutations_never_decode_to_a_delta`、
`a_rejected_apply_leaves_no_half_tree`、`replaying_an_incremental_delta_is_idempotent`、
`one_component_change_puts_exactly_one_instance_on_the_wire`、
`removal_and_variant_switch_have_distinct_tags_and_counts`、`op_tags_are_explicit_and_round_trip`、
`each_budget_dimension_minus_one_is_rejected`、`unusable_budgets_fail_closed`、
`generation_gate_reports_every_outcome`、`empty_transition_and_stale_transition_are_distinct`、
`canonicality_is_enforced_on_decode`、`checksum_mismatch_and_length_mismatch_are_distinct`、
`chunk_index_bounds_are_validated`、`persistence_contracts_are_enforced`、
`wire_and_session_carry_scene_tree_frames`、
`session_gates_scene_tree_publishers_and_allows_resync_requests`。

## 11. 会话与传输接入

- `WireCodecError` 新增 `SceneTree(SceneTreeError)`，wire kind `KIND_SCENE_TREE = 6`
  （驻留是 5，不复用）。
- `WorldMessage::SceneTree(SceneTreeFrame)`：差分分片走
  `Session::authorize_replication_publish`（需要 `ReplicationPolicy` 允许且 actor 是当前
  authority），重同步请求不需要发布权限即可发出。
- `WorldMessage::Residency` 与 `WorldMessage::SceneTree` 共用同一套发布权限检查，
  避免两套复制协议出现权限口径差异。
