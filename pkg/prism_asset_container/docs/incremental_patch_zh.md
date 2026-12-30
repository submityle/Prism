# 容器增量更新（`PAP1` patch 段）

- 版本：v0.1.0
- 状态：SHIPPED（写入 / 读取 / 压实 / 预算 / 错误矩阵均有可执行证据）
- 证据：`text/integration/incremental_patch.rs`（10 项）

## 1. 方案选择：容器内追加 patch 段

增量更新产出的是**一段追加在 base 容器字节之后的 `PAP1` 段**，而不是独立的 patch 文件。

理由：

1. **字节复用是天然结果，不是约定。** 新容器的前 `base.total_len` 字节就是 base 容器原样字节，
   任何未改动 entry 的存储区间与偏移必然逐字节相同，无需在两侧维护「引用」关系。
2. **交付物只有一个。** 独立 patch 文件必须再约定配对、校验 base、命名与分发顺序；
   追加段把这些都放进了容器自己的 header（`base_total_len` + `base_content_hash`）。
3. **读取路径退化为一次拼接。** `IncrementalPatch::apply` 只做 `base bytes ++ segment`，
   没有合并写入、没有重排，失败时不会产生半成品。
4. **旧容器零成本。** 无尾段时读取路径与之前完全相同（`patch: None`），既有 162 项测试全部照旧。

代价与取舍：base 容器本身**不被修改**（写时复制语义），磁盘上同时存在 base 与「base + 段」；
压实由 `compact` 显式完成，不隐式触发。

## 2. `PAP1` 段格式

小端。段的起始偏移必须是 base 容器的 `total_len`；一个容器可顺序追加**多段**，
第 N 段的 base 摘要要求等于容器自身 header 的 `content_hash`（即 base 内容，不含更早的段）。

### 2.1 段头（96 字节）

| 偏移 | 长度 | 字段 |
| --- | --- | --- |
| 0 | 4 | magic `PAP1` |
| 4 | 2 | 版本，当前 `1` |
| 6 | 2 | 段头长度，必须 `96` |
| 8 | 4 | 保留，必须 `0` |
| 12 | 4 | 记录数 |
| 16 | 8 | 段总长（含头、记录区、payload 区） |
| 24 | 8 | base 容器 `total_len` |
| 32 | 32 | base 容器 `content_hash` |
| 64 | 32 | `blake3(段头[0..64])` |

### 2.2 记录（88 字节，按 `guid` 严格递增）

| 偏移 | 长度 | 字段 |
| --- | --- | --- |
| 0 | 16 | `guid` |
| 16 | 1 | 类型：`1` Upsert，`2` Delete |
| 17 | 1 | codec：`0` Raw，`1` Deflate（`2` BlockDeflate 不支持） |
| 18 | 2 | 保留，必须 `0` |
| 20 | 4 | 保留，必须 `0` |
| 24 | 8 | 解码后长度 `raw_len` |
| 32 | 8 | 存储长度 `stored_len` |
| 40 | 32 | `blake3(解码后 payload)` |
| 72 | 4 | 对齐，必须为 2 的幂；Delete 必须 `1` |
| 76 | 4 | 保留，必须 `0` |
| 80 | 8 | payload 在段内的偏移 |

记录区之后紧跟 payload 区，Upsert 的 payload 按记录顺序连续排布，
最后一条 payload 的末尾必须等于段总长（无尾部填充）。Delete 记录的全部 payload 字段为 0。

### 2.3 不变量

- `guid` 在同一段内严格递增且不重复（`PatchDuplicateGuid`）；
- 篡改段头、记录或 payload 的任意 1 bit 都被 `blake3` 拦截（`PatchHashMismatch`）；
- 段总长与实际字节数一致，否则 `InvalidHeader`；截断 payload 为 `Truncated`；
- base 长度或摘要不符为 `PatchBaseMismatch`；base 为 v1（无 chunk table）为 `PatchBaseVersionUnsupported`。

## 3. 读取路径

`ContainerReader` 在 v2 解析成功后尝试解析尾段，并把结果保存在 `patch: Option<PatchView>`：

- `contains` / `entry` / `guids` 在**逻辑视图**上工作：base 目录 ∪ 各段 Upsert − 各段 Delete
  （`guids()` 合并后仍按 `guid` 升序，`guid` 目录语义不变）；
- patch 记录的合成 entry 报告 `chunk_id = PATCH_CHUNK_ID`（`u32::MAX`，base 目录不可能分配），
  `offset` 为段内绝对偏移，`codec` 为记录 codec；
- `read_range` / `read_all` / `entry_payload` 命中 patch 时从已校验的 payload 切片或整体交付，
  Deflate 记录交付的是**解码后**字节；`read_all` 仍以段内 `blake3` 复核；
- 被删除或从未存在的 `guid` 返回 `MissingAsset(guid)`（`read_range` / `read_all` / `entry_payload` 一致）；
- 批量读取（`read_ranges` / `read_ranges_into`）在批次触及 patch entry 时退化为逐请求服务，
  base 内部仍按原有物理范围合并规则处理，输出顺序与计数不变；
- `mmap` 特性下 `MmapV2DirectoryView` 同样解析尾段：`entry` 命中 patch 时不进映射窗口，
  `entry_payload` 返回 `Owned`，`stream_entry_payload` 一次交付并报告 `windows: 1`；
  视图的 `content_hash` 仍是 base 内容的摘要（尾段不参与），因而不含 patch 的容器摘要完全不变；
- **长度语义**：`info.total_len` 是 base 容器长度（不含尾段），`source.len()` 才是文件长度。
  当 `total_len < 文件长度` 时，尾部必须以 `PAP1` 开头且至少有 96 字节，
  否则按「header 谎报长度」处理为 `InvalidHeader`——这正是旧测试
  `adversarial_parse.rs::v2_header_field_matrix_is_rejected` 的 “total length short” 用例。

## 4. 压实

`compact(base, patches) -> Vec<u8>`（以及 `canonical_container(entries)`）：

1. 按段的顺序叠加，得到最终 `guid → bytes` 集合（Upsert 覆盖，Delete 移除）；
2. 以规范顺序（`guid` 升序）重建：`ChunkPolicy { max_chunk_size: 64 MiB, chunk_alignment: 4096, max_chunks: usize::MAX }`
   规划 chunk，`ContainerWriter::finish_with_chunk_compression(plan, 4096, Codec::Raw)` 落盘；
3. 结果是一个**普通 v2 容器**，不带任何 `PAP1` 段，可直接作为新的 base。

等价性是硬性断言：`compact` 的输出与「用最终 entry 集合独立重建」的容器**逐字节相同**，
包括目录顺序、chunk 划分、chunk table 与零填充。测试里重建路径自己调用
`ChunkPlanner` + `ContainerWriter`（不经 `compact`），因此顺序、对齐或 chunk 划分的
任何偏差都会失败。

## 5. 预算与 fail-closed

`PatchLimits` 是独立于 `ContainerReadLimits` 的策略（后者字段集合已被既有测试按字面量使用，不能扩充）：

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `max_record_count` | 65 536 | 单次构建 / 单个容器累计的 patch 记录数 |
| `max_segment_bytes` | 256 MiB | 单个段的字节数 |
| `max_base_bytes` | 1 GiB | base 容器长度 |
| `max_work_bytes` | 512 MiB | 写入 / 读取的工作量上界：段字节 + 记录 payload 解码字节之和 |

写入（`build`）与读取（挂载、`compact`）使用**同一口径**，因此同一个上限在两侧同时成立：

- 恰好等于上限可通过，少 1 字节/1 条即抛 `ResourceLimit { resource, requested, limit }`；
- 失败不产生任何部分输出：`build` 在完整校验与测量之后才返回 `IncrementalPatch`，
  挂载在解析失败时不构造 `ContainerReader`（错误的 `ResourceLimit` 直接返回，调用方拿不到半成品视图）；
- 读取侧的工作量还会按段累加，多段叠加超过上限同样拒绝。

## 6. 显式错误

| 错误 | 触发条件 |
| --- | --- |
| `NotAPatchSegment` | 对裸段调用 `PatchView::parse` 时 magic 不符 |
| `PatchUnsupportedVersion(v)` | 段版本未知 |
| `PatchBaseMismatch { expected, found }` | 段的 base 摘要与容器不符 |
| `PatchBaseVersionUnsupported(v)` | base 不是 v2（无 chunk table，无法用偏移复用） |
| `PatchDuplicateGuid(g)` | 同一段内同一 `guid` 出现两次 |
| `PatchDeleteMissing(g)` | 删除 base 与更早段都不存在的 `guid` |
| `PatchHashMismatch` | 段头 / 记录 / payload 摘要不符 |
| `InvalidHeader` | 尾部不是合法 patch 段，或段内长度字段自相矛盾 |
| `Truncated` | 段声明长度超过文件剩余字节 |
| `ResourceLimit { .. }` | 任一预算超限 |

## 7. 证据

`text/integration/incremental_patch.rs`：

| 测试 | 证明 |
| --- | --- |
| `unchanged_entries_reuse_base_bytes_and_offsets` | 更新 1 个 entry 后，其余 entry 的 `offset`/`chunk_id`/`stored_len` 不变，且存储字节区间与 base **逐字节相同**（比较 `chunk.offset..chunk.offset+stored_len`，不是解码后比较）；`patched[..base.len()] == base` |
| `patched_view_delivers_expected_bytes_and_deleted_guids_are_missing` | 每个 `guid` 的交付字节等于预期；删除的 `guid` 在 `read_all`/`read_range`/`entry_payload` 上均为 `MissingAsset`；`guids()` 为合并后的升序视图 |
| `deflate_patch_records_deliver_decoded_bytes` | Deflate 记录存储字节更小、交付的是解码后原文，逐位篡改被拒 |
| `compact_is_byte_identical_to_a_direct_rebuild` | 两段链式 patch 压实后与独立重建逐字节相同，且压实结果不再含段 |
| `tampered_patch_segment_is_rejected` | 段头 / 记录 / payload 各翻转 1 bit 均 `PatchHashMismatch`；截断 1 字节为 `Truncated` |
| `patch_limits_reject_one_unit_short_without_partial_output` | 四项预算「等于上限通过、少 1 被拒」，写入与挂载两侧都断言 `resource`/`requested`/`limit` 精确值 |
| `range_backed_mount_parses_the_patch_segment` | `RangeSource` 后端（无 `mmap`）同样解析尾段并服务 |
| `batch_reads_serve_patch_and_base_entries` | 一个批次混合 patch 与 base entry 时输出顺序与字节都正确 |
| `patch_errors_are_explicit` | 删除不存在、重复 `guid`、base 摘要不符、v1 base、非 patch 尾部各自的错误 |
| `base_container_without_a_patch_stays_unchanged` | 无段容器 `patch().is_none()`，目录/长度/内容与规范重建一致 |

## 8. 边界

- 段只支持 Raw / Deflate；BlockDeflate 记录被 `CodecNotSupportedForLayout` 拒绝
  （块索引需要独立布局，超出「最小追加」的范围）。
- 段内不做 payload 对齐（记录只记录 `alignment` 供压实参考，写入端固定 `1`）；
  压实按规范 4096 对齐。
- 不自动压实、不做 GC：旧段会留在文件里，直到调用方执行 `compact` 并替换 base。
- `MmapV2DirectoryView::guids()` 仍只枚举 base 目录；逻辑合并视图由 `ContainerReader::guids()` 提供。
- 尾段解析要求整段可读（顺序追加、不支持乱序或重叠段）。
