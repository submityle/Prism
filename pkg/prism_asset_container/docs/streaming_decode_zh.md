# Entry 级流式解压与有界并发（中文说明）

本文说明 `MmapV2DirectoryView` 的流式读取路径：它解决什么问题、API 怎么用、
背压语义是什么、四项预算如何 fail-closed，以及哪些情况会被显式分类而不是静默整解。

## 1. 问题

压缩 chunk 解码后是一段连续字节，entry 只是其中一个窗口。旧路径
(`entry_payload`) 必须先把整个 chunk 解出来才能切片交付：

- 尾部字节被解压只为了丢弃；
- 一个 chunk 有多个 entry 时，每个 entry 都共用同一次整 chunk 解码，小 entry 也要付整个 chunk 的解码成本。

流式路径只解到 entry 自己的末尾，代价可测且可断言。

## 2. API

```text
view.entry_payload_incremental(guid) -> Result<IncrementalDelivery, ContainerError>
view.entry_payload_incremental_with_backend(guid, &dyn BlockDecodeBackend) -> ...
```

- `IncrementalDelivery::Delivered { payload, report }`：交付成功。`report`
  给出路径与代价：
  - `IncrementalPath::Inline`：patch 已物化载荷，零解码；
  - `IncrementalPath::Mapped`：raw chunk 或覆盖区间全为 raw block，零拷贝窗口；
  - `IncrementalPath::Windowed`：按需解出 entry 窗口；
  - `decoded_bytes`：本次真正解出的字节数；
  - `chunk_raw_bytes`：旧路径必须解出的字节数（对照基线）；
  - `blocks`：`BlockDeflate` 下解码的 block 数。
- `IncrementalDelivery::NotStreamable { codec }`：该 codec 与后端组合无法增量解码，
  本次**没有解码任何字节**，并计入 `StreamDecodeStats::not_streamable`。它不是错误，
  但如果调用方要求增量收益，应据此回退到整解路径或换后端。

交付字节与 `entry_payload` 逐字节相同，并按 entry 校验和校验。

## 3. 偏移策略

- `Deflate`（整 chunk 一个流，无法随机访问）：从 chunk 起点顺序 inflate，前缀经固定
  64 KiB sink 丢弃，产出跨过窗口末尾立即停止。entry 在 `[o, o+n)` 时只解出 `o+n`
  字节，chunk 尾部不解。源码调用面：`stream_decode::inflate_window`。
- `BlockDeflate`（块索引）：只解码覆盖窗口的 block
  (`BlockIndex::decode_range_with_backend_report`)，`uncompressed_bytes` / `blocks`
  直接进入 `IncrementalReport`。整 chunk 不会被解码。
- `Raw`：直接借用映射窗口。

窗口按 `(chunk_id, start, end)` 精确匹配缓存（LRU，容量复用
`PayloadCacheLimits` 的槽数与字节上限），同一窗口的并发请求合并到一次解码
（leader/waiters），所以重复与并发请求不重复付解码成本。

**决策点**：增量路径不校验 chunk 整体校验和（校验它必须整解，正是要避免的成本），
只校验 entry 校验和；`BlockDeflate` 窗口额外有每 block 校验和。需要整 chunk 校验的
调用方应使用 `entry_payload`。

**决策点**：窗口缓存只做精确键匹配，不做包含关系复用。包含匹配（例如用已缓存的
`0..4096` 服务 `1024..2048`）会把「缓存命中」与「多解了字节」混在一起，收益与
可断言性都不如按 entry 边界对齐的缓存；entry 窗口集合天然有限。

## 4. 有界并发与背压

`StreamDecodeLimits`：

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `max_concurrent_decodes` | 4 | 同时在飞的解码数 |
| `max_waiters` | 32 | 等待同一个在飞窗口解码的请求数 |
| `max_decode_bytes` | 256 MiB | 单次解码请求的字节上限 |
| `max_total_decode_bytes` | 64 GiB | 视图生命周期内累计解码字节上限 |

`StreamPressureStats`（`view.stream_decode_stats().pressure`）暴露
`in_flight`、`waiting`、`rejected`、`peak_in_flight`、`peak_waiting`、
`in_flight_bytes`、`peak_in_flight_bytes`，调用方可据此在**下一次**请求前降速，
而不是被无界阻塞。

超限一律显式返回 `ContainerError::ResourceLimit { resource, requested, limit }`：

| 场景 | `resource` |
| --- | --- |
| 在飞解码数超限 | `stream decodes` |
| 等待者超限 | `stream decode waiters` |
| 单次解码字节超限 | `stream decode bytes` |
| 累计解码字节超限 | `stream decode total bytes` |

拒绝发生在任何 source 读取与缓冲分配之前，且不改变缓存、字节计数与在飞计数
（并发上限拒绝时已扣的累计字节会回滚）。四项预算全部 fail-closed。

预算顺序是最便宜且最能提前拒绝的先检查：单次字节 → 累计字节 → 并发在飞；
等待者上限在加入等待队列时检查。

## 5. 配置

```text
view.with_stream_decode_limits(StreamDecodeLimits::new(4, 32, 1 << 20, 1 << 28))
view.stream_decode_limits()
view.with_payload_cache_limits(PayloadCacheLimits::new(2, 1 << 20, 1 << 20, 8)) // 同时重建窗口缓存容量
view.clear_payload_cache()  // 同时清空窗口缓存
view.stream_decode_stats()
```

和 `with_payload_cache_limits` 一样，这些 ceiling 由 view 的 clone 共享，必须在交付
第一个 entry 或 clone 之前设置。

## 6. 证据

`text/integration/stream_backpressure.rs`（由 `payload_cache.rs` 通过
`#[path]` 引入，因为 `text/` 不在 Cargo 自动发现路径里且 `Cargo.toml` 不在写集内）：

- `streaming_matches_the_whole_chunk_path_for_every_codec`：raw / Deflate /
  BlockDeflate 三种 codec 的交付字节与整解路径逐字节相同，raw 走 `Mapped` 且零解码；
- `deflate_window_inflates_only_up_to_the_requested_end`：1024 字节 entry 在 66560
  字节 chunk 中只解 1024 字节，尾部 entry 才付 66560；
- `block_window_decodes_only_covering_blocks`：128 KiB 双 block chunk 中只解 1 个 block；
- `concurrency_ceiling_refuses_the_excess_and_reports_pressure`：4 并发、上限 2 →
  2 成功 2 显式 `stream decodes` 拒绝，`peak_in_flight == 2`；
- `waiter_ceiling_refuses_the_excess_crowd`：上限 1 → 1 waiter 入队、第 3 个显式
  `stream decode waiters` 拒绝，leader 只解一次；
- `single_decode_budget_refuses_one_byte_short_without_side_effects` /
  `total_decode_budget_refuses_the_cumulative_overflow`：各差 1 字节被拒，零 source 读取、
  零缓存写入、计数不变；
- `non_incremental_backend_is_classified_instead_of_whole_chunk_decoded`：不能解窗口的
  后端被分类为 `NotStreamable` 并计数，零读取零解码，而整解路径仍然可用；
- `window_cache_and_delivery_cache_compose`：一个 chunk 多 entry 时窗口解码次数与命中
  可断言，整解缓存与窗口缓存互不干扰。
