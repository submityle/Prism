# 世界网络层驻留状态增量复制（`residency_delta`）

本文件记录 `pkg/prism_world_network/src/residency_delta.rs` 的线上格式、版本语义、
分片策略与预算规则。实现只依赖 `alloc`，不引入新 crate，保持 crate 既有的
`no_std`（`default = []`）可编译性。

## 1. 驻留集合模型

服务器侧的驻留集合（resident set）是三个正交部分：

| 部分 | 类型 | 规范化键 |
| --- | --- | --- |
| 驻留 sector 集合 | `BTreeSet<SectorId>` | `(level, x, y, z)` |
| 树登记 + 每树绑定 | `BTreeMap<SceneTreeKey, ResidentTree>` | `(template, id)` |
| 每树实例变体 | `ResidentTree::variant: Option<InstanceVariant>` | 同上 |

`ResidencyState` 由构造即保证规范化：sector 升序、树升序、每树绑定按
`EntityBinding::entity` 升序且同 entity 只能出现一次（重复即
`ResidencyError::DuplicateKey`）。

## 2. 线上格式

### 2.1 差分分片帧（kind = 1）

固定 38 字节头 + 变长 payload + 4 字节尾校验，小端：

| 偏移 | 字节 | 字段 | 说明 |
| --- | --- | --- | --- |
| 0 | 4 | `magic` | `b"PWR1"` |
| 4 | 1 | `protocol_version` | 当前 1 |
| 5 | 1 | `kind` | 1 = 差分分片，2 = 全量重同步请求 |
| 6 | 8 | `base_version` | 该差分适用的客户端版本；0 表示全量快照 |
| 14 | 8 | `target_version` | 应用后的版本，必须 `> base_version` |
| 22 | 2 | `chunk_total` | 本条消息的分片总数，`1..=64` |
| 24 | 2 | `chunk_index` | 本分片序号，1 基，`1..=chunk_total` |
| 26 | 4 | `body_bytes` | 重组后 body 的总字节数（每片都携带，用于前置校验） |
| 30 | 4 | `body_checksum` | 重组后 body 的 CRC-32（IEEE，复用 `prism_world_persist::checksum32`） |
| 34 | 4 | `chunk_len` | 本片 payload 字节数，必须等于帧长 − 42 |
| 38 | n | `payload` | body 的一个连续切片 |
| 38+n | 4 | `frame_checksum` | 覆盖 `[0, len-4)` 的 CRC-32 |

### 2.2 全量重同步请求（kind = 2，定长 18 字节）

| 偏移 | 字节 | 字段 |
| --- | --- | --- |
| 0 | 4 | `magic` |
| 4 | 1 | `protocol_version` |
| 5 | 1 | `kind` = 2 |
| 6 | 8 | `have_version` 客户端当前持有的版本 |
| 14 | 4 | `frame_checksum` |

服务器对该请求的应答是 `base_version = 0` 的快照差分，因此客户端落后任意代都能用
同一条应用路径收敛。

### 2.3 body 布局

body 以 6 个 `u16` 计数开头，顺序即分节顺序，便于**在读取任何 payload 之前**
用声明计数做预算前置校验：

| 序 | 计数 | 元素编码 | 每项字节 |
| --- | --- | --- | --- |
| 0 | `sector_removals` | `level u8 + x/y/z i64` | 25 |
| 1 | `sector_additions` | 同上 | 25 |
| 2 | `tree_removals` | `template u128 + id u64` | 24 |
| 3 | `tree_registrations` | 同上 | 24 |
| 4 | `tree_rebindings` | 树键 + `bindings u16` + 每绑定 `entity u64 + local u64` | 24+2+16n |
| 5 | `variant_updates` | 树键 + 存在标志 u8 + [持久化标志 u8 + `PersistentId` u128] + `tier` u8 + `overrides_len` u32 + `encode_delta` 帧 | 24+3..+n |

语义要点：

- **removal / addition 是绝对操作**：移除未持有的 sector 报
  `RemoveUnknownSector`，重复添加报 `AddResidentSector`；错误不会被当成空操作吞掉。
- **rebinding 是替换而非增量**：一条 rebinding 完整替换该树的绑定集合，因此重放收敛。
- **variant 更新携带 `Option`**：`None` 表示显式清除变体，与「未变更」区分开。
- **全量快照（`base_version = 0`）先清空接收侧**，随后按同样规则应用。

## 3. 版本与幂等语义

`ResidencyState::gate` 的判定表（`current` = 客户端版本）：

| 条件 | 结果 | 含义 |
| --- | --- | --- |
| `current == target` | `AlreadyCurrent` | 重放，状态不动 |
| `base == 0` 且 `current < target` | `Apply` | 全量快照，替换任意旧代 |
| `base == 0` 且 `current > target` | `Stale` | 过期快照，丢弃 |
| `current == base` | `Apply` | 正常增量 |
| `current < base` | `RequiresFullResync(BehindBase)` | 落后于基代，必须请求全量 |
| `current > target` | `Stale` | 比差分更新，丢弃 |
| `base < current < target` | `RequiresFullResync(CrossGeneration)` | 跨代，必须请求全量 |

三条不变式：

1. **原子性**：`apply` 在 `self` 的克隆上完成全部操作后才交换，任何一步失败都保持
   `ResidencyState` 逐位不变。
2. **幂等性**：同一条差分应用两次，第二次返回 `AlreadyCurrent{version}`；所有操作都是
   绝对赋值（集合插入/删除、替换、`Option` 设置），没有相对计数。
3. **不静默错配**：落后、超前、跨代三类不一致都返回显式结果，`Stale` 与
   `ResyncRequired` 绝不修改状态，也绝不把畸形版本区间当成空差分。

## 4. 分片与重组

`ResidencyDelta::encode_frames(budget, max_chunk_body)` 把规范化 body 切成
`chunk_total = ceil(body_len / capacity)` 片，`capacity = min(budget 上限, max_chunk_body)`；
超过 `MAX_RESIDENCY_CHUNKS = 64` 直接 `BudgetExceeded`，不产生任何帧。

`ResidencyChunkAssembler::push` 的语义：

| 情形 | 结果 |
| --- | --- |
| 乱序到达 | 缓冲，返回 `NeedMore{received, total, missing}` |
| 同一 index、字节完全相同 | 幂等吸收，返回 `Duplicate{index}` |
| 同一 index、字节不同 | `ConflictingChunk(index)` |
| 同一条消息的不同片头字段不一致 | `ChunkHeaderMismatch{field}` |
| 缺片 | 永远 `NeedMore`，不产出部分差分 |
| 收齐 | 校验 `body_bytes` 与 `body_checksum`，再 `decode_body`，成功后重置 |

因此「丢片」是可检测且可续传的（`missing()` 给出一基缺口列表），「重复片」被幂等吸收，
两者都不会得到半条消息。

## 5. 预算（fail-closed）

| 预算 | 默认值 | 计数口径 |
| --- | --- | --- |
| `max_message_bytes` | 64 KiB | 单条重组后消息的 body 字节数 |
| `max_sectors` | 512 | 添加 + 移除的 sector 数 |
| `max_trees` | 1024 | 登记 + 移除的树数 |
| `max_bindings` | 8192 | 所有 rebinding 携带的绑定数 |
| `max_variants` | 1024 | 变体条目（含清除） |

规则：任一计数或字节数超出即 `BudgetExceeded{kind, limit, requested}`；
`0` 不是「无限制」而是 `EmptyBudget`；预算小到装不下一帧是 `MessageTooSmall`。
编码、解码、重组三条路径都先校验声明值再读/写 payload，超限不会产出部分帧。
`ResidencyBudget::TRANSPORT_CEILING` 只做结构性上限，传输层不承担复制策略。

## 6. 错误分类

`ResidencyError` 全部显式且 `Clone + Debug + Eq + PartialEq`：
传输/结构类（`UnexpectedEof`、`InvalidMagic`、`UnsupportedVersion`、`UnsupportedKind`、
`InvalidLength`、`LengthOverflow`、`MessageTooLarge`、`MessageTooSmall`）、
预算类（`EmptyBudget`、`BudgetExceeded`）、
版本类（`InvalidVersionSpan`）、
分片类（`InvalidChunkCount`、`InvalidChunkIndex`、`ChunkChecksumMismatch`、
`ChunkHeaderMismatch`、`ConflictingChunk`、`BodyLengthMismatch`、`BodyChecksumMismatch`）、
规范化类（`DuplicateKey`、`NotCanonical`、`ConflictingKey`）、
状态类（`RemoveUnknownSector`、`AddResidentSector`、`RemoveUnknownTree`、
`AddRegisteredTree`、`UnknownTree`）、
外部契约类（`Scene(SceneSegmentError)`、`Codec(CodecError)`）、
资源类（`AllocationFailed`）。解码路径不 panic，畸形输入不会被当作空差分。

## 7. 可执行证据

`text/unit/residency_delta_tests.rs`（18 个测试，经 `src/residency_delta.rs` 的
`#[cfg(test)] #[path = ...]` 引入；本 crate 不注册 `[[test]]`，故只放在 `text/unit/`）。

| 证据 | 用例 | 真实规模 |
| --- | --- | --- |
| 往返（3 档） | `small/medium/boundary_residency_delta_round_trips_*` | 小：2 sector / 1 树 / 1 绑定 / 1 变体，body 176 B，单帧 218 B；中：64 / 32 / 128 / 11，body 5964 B，单帧 6006 B，128 B 分片 = 47 片；边界：512 / 1024（恰为默认上限），body 37388 B，单帧 37430 B |
| 幂等 | `replaying_a_delta_is_an_empty_operation`、`incremental_delta_over_a_live_state_converges_and_replays_inertly` | 重放返回 `AlreadyCurrent`，状态逐位相等；第二代差分 2 移除 / 1 新增 / 2 重绑定 / 1 变体，重放同样惰性 |
| 版本门（3 情形） | `version_gate_behind_base_*`、`version_gate_ahead_is_rejected_*`、`version_gate_cross_generation_*` | 落后 → `BehindBase` + 快照可应用；超前 → `Stale` 且状态不变；跨代 → `CrossGeneration`；恰好等于 base → `Apply` |
| 分片（3 情形） | `out_of_order_chunks_*`、`a_missing_chunk_never_yields_a_partial_delta`、`duplicate_chunks_are_absorbed_*` | 47 片逆序到达，缺口列表最大 46 项；丢 1 片时 46 次 `NeedMore` 且补片后完成；重复片被吸收，改字节重复 → `ConflictingChunk`，改片头 → `ChunkHeaderMismatch` |
| 预算（5 项各减一） | `every_budget_reduction_by_one_fails_closed` | 5 个预算各减 1 全部 `BudgetExceeded`（`encode_frames` 也 Err，无部分消息）；同值恰好通过；`decode_body` 对声明计数同样 fail-closed |
| 畸形输入 | `truncation_never_decodes`、`every_single_bit_flip_is_rejected`、`seeded_random_mutations_never_panic` | 逐字节截断（帧、请求、传输包三种前缀）全 Err；218 B 帧 × 8 bit = 1744 次单 bit 翻转全 Err；512 次 seeded 多 bit 变异全 Err，256 次随机字节、256 次随机 body 零 panic |

## 8. 决策点与未完成边界

- **全量快照复用差分路径**（`base_version = 0`）而不是独立消息，代价是接收侧必须先清空，
  收益是只有一条应用/校验路径。
- **重绑定用替换而非差量**：换来的幂等性比省字节更重要；绑定规模由 `max_bindings` 兜底。
- **`Text` 层没有 `[[test]]` 注册**：写集不含 `Cargo.toml`，因此分片/往返证据全部落在
  `text/unit/`，由 `src` 侧 `#[path]` 引入（与 `prism_world_persist` 既有布局一致）。
- **未做的边界**：不提供「跨多个 `target_version` 链式追赶」（跨代一律要求全量）、不做
  变体 override 的字段级差量（`OverrideDelta` 整体编码）、不做服务端背压/重传调度
  （`missing()` 只暴露缺口，重传由上层决定）。
