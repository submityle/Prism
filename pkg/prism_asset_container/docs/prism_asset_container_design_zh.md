# Prism Asset Container 设计

- 版本：v0.1.0
- 适用引擎：Prism
- 状态：SHIPPED（下述本地容器读取切片）；完整发行与流送目标单独验收。
- 对应总设计：`docs/prism_asset_design_zh.md` §10.5、§23.7；
  `docs/prism_asset_build_design_zh.md` 实施状态及可执行验收矩阵。

## 1. 容器与预算契约

v1 记录独立 payload；v2 以独立 Chunk Table 保存 Raw/Deflate/BlockDeflate Chunk，目录
保存 Chunk 内原始偏移。BlockDeflate 使用独立 `PRBLKDF2` header/index 和逐 block
Raw/raw-DEFLATE，可按逻辑范围只读取命中 block；挂载校验目录、长度、偏移、零填充、
block hash 与完整原始内容哈希。整 Chunk Deflate 仍是完整单元解码。Raw-only 批次按
物理范围合并；压缩批次按单元或命中 block 去重解码，结果保持调用方顺序。

`ContainerReadLimits` 在分配/解码前限制：文件长度、编码元数据总字节、
entry/chunk 数量、单元 stored/raw 长度、展开比例、输出字节，以及一次挂载
累计解码校验字节。`ContainerReadBudget` 用原子预留约束共享 mount/clone
的活跃字节缓冲，所有错误路径由 RAII 归还；没有空间时返回 `ResourceLimit`，
不阻塞等待其他读取完成。底层字节分配使用可失败的容量预留。

挂载 v2 压缩内容按 Chunk 顺序验证，最多保留一个解码 Chunk，避免按 GUID
交错访问导致同时缓存所有 Chunk。`read_ranges` 在首次 I/O 前验证整个批次，
重复请求的输出分别计费，但同单元只解码一次。Manifest/VFS 的 owned-range
入口使用同一预算，不允许先分配输出再检查限额。

## 2. v2 entry 交付的零拷贝分类

`CellPayload` 有三种交付形态，分类**逐 entry** 由校验过的布局决定，而不是按 chunk 的
codec 一刀切：

| 形态 | 触发条件 | 复制次数 | 计数器 |
|---|---|---|---|
| `Mapped` | `Codec::Raw` chunk | 0 | `mapped_windows` |
| `Mapped` | `BlockDeflate` chunk 中，覆盖该 entry 的**每个** block 都是 raw（`codec == 0 && stored_len == raw_len`） | 0 | `mapped_windows` |
| `Shared` | 其余 `BlockDeflate` / 整 chunk `Deflate`（覆盖范围内至少一个 deflate block） | 1 次/整 chunk，peer 只切片 | `chunk_decodes` + `chunk_cache_hits` + `shared_slices` |
| `Owned` | 非映射后端（memory / file / remote range） | 1 次/entry | — |

判据来源：`parse_index` 强制 raw/stored 两个 cursor 连续递增，因此覆盖 entry 的 raw
block 在 stored 空间同样连续，且其字节与解码结果逐字节相同；窗口锚定在**首个覆盖
block** 上：`data_offset + anchor.stored_offset + (raw_offset - anchor.raw_offset)`。
锚点取自覆盖 block 自身，所以前面存在压缩 block 只移动 stored cursor、不破坏借用
（混合 chunk 中压缩块之后的 raw 块仍可借用）。反之，覆盖范围内只要有一个 deflate
block，解码结果就不可能落在映射里，必须真解码。

三条路径都对交付字节重新做 `blake3` 与目录 hash 比对，因此分类判断即使有误也只可能
`HashMismatch` fail-closed，不会交付坏字节。

### 共享解码与预算

每个 `MmapV2DirectoryView` 只保留一个 `Arc<SharedChunk>`（外加其 `BlockIndex`）：
同 chunk 的 N 个 entry 只解码一次，其余 N-1 次命中缓存并切片，指针按各自
`raw_offset` 落在同一解码 buffer 内。解码 buffer 的 `ContainerReadBudget` 预留随
`SharedChunk`/借用它的 payload 存活，`clear_payload_cache()` 显式释放；已交付的
payload 保留自己的引用，仍然有效。计数器为 `AtomicU64`，raw 借用交付不加锁。

### 流式游标边界

`stream_entry_payload` 按 block 粒度回调（单窗口 ≤ 一个 block），用于大于 in-flight
预算的 payload；它不写共享解码缓存，峰值内存≈单 block + 一个 block 索引。
**整 chunk `Deflate` 没有 block 索引，无法增量解码**，此时返回
`EntryStreamStatus::NotStreamable { codec }` 且不消费任何字节（未实现 inflate 增量
游标），这是本次交付的明确边界。压缩块本身仍不可借用：deflate 输出天然不在映射内。

## 3. 边界与未覆盖项

返回 `Vec` 之后的驻留、调用方提供的内存、已存在的 memory-backed 文件、
元数据树节点及解压库内部状态不计入活跃字节缓冲；元数据仍受编码长度和
记录数的独立上限约束。本预算不是整个进程的精确 heap 限额。

挂载需要读取和验证完整内容，并非懒校验远程挂载。range source 在 reader
生命周期内必须不可变；`read_all` 再校验 payload hash，局部读取不认证发布者。
GPU Huffman/GDeflate、加密、远程发行和 DirectStorage 形态队列仍是 PLANNED；
BlockDeflate 的 CPU block 索引/范围读取已交付，但不得以本切片的通过替代这些目标的验收。

## 4. 多维质量评估

| 维度 | 现状与取舍 |
|---|---|
| 性能 | 单 Chunk 活跃解码、批次去重、Raw coalescing；raw entry 与 raw block entry 零复制交付，压缩 entry 整 chunk 只解码一次；尚无规模吞吐基准，挂载完整校验有成本 |
| 效果 | 原始字节、hash、输出顺序与短读错误保持严格一致 |
| 易用性 | 默认限额与显式 shared budget；owned-range 防止桥接错误分配 |
| 易维护性 | 预算集中在独立模块，不把驻留/渲染逻辑混入容器 |
| 易拓展性 | RangeSource 隔离后端；可共享预算跨 mount；新增 codec 只需实现 block 判据或回退 Shared |
| 易迭代性 | wire v1/v2 不变；资源拒绝为结构化新错误 |
| 健壮性 | 恶意长度、批次预验证、并发拒绝、源故障及 RAII 回收均有回归 |
| 安全 | 新代码无 unsafe；哈希不等于认证，明确不可变源与非精确 heap 边界 |

## 5. 验证

2026-12-30（mmap feature，隔离 target，jobs=2）：
`cargo test -p prism_asset_container --features mmap --offline` 通过 138 项
（单元 93 + block_format 11 + chunk_payload_copy 7 + optional_dependencies 9 +
payload_view 8 + read_budget 10），默认 feature 下 118 项通过。

`text/integration/chunk_payload_copy.rs` 的 7 项覆盖本次交付：

- raw chunk entry 的 `range.start == chunk.offset + entry.raw_offset`，指针恰为
  映射基址 + `range.start`，交付期间源读取次数与字节数均不变。
- 不可压 `BlockDeflate` chunk（整块 raw）零解码借用：窗口锚在 `data_offset`，
  只读 header+index，重复交付不再产生读取。
- 混合 chunk（block0 zero 可压、block1 随机不可压）：先交付可压 entry 强制一次
  解码，其后 raw block entry 仍 `Mapped`，证明分类与交付顺序无关。
- 整 chunk `Deflate` 三 entry 同 chunk：`chunk_decodes == 1`、
  `chunk_cache_hits == 2`、`shared_slices == 3`，源读取恰好 1 次、恰好
  `chunk.stored_len` 字节，三个 payload 指针按各自 `raw_offset` 间隔。
- 共享解码在 `in_flight_bytes` 中如实计费，`clear_payload_cache()` 后归零。
- 流式：4 block entry 回调 4 个窗口（0/65536/131072/196608），拼接等于
  `read_all`，峰值活跃 < entry 长度，结束后只保留 4×80 字节 block 索引。
- memory 后端是唯一 `PayloadKind::Owned` 回退，且 `payload_delivery_stats()`
  返回 `None`。

## 6. 可选签名段（追加，2026-12-31）

容器内的哈希链只证明「字节与自身声明一致」，不证明「这些字节来自谁」。本切片追加一个
**可选**尾段，为「解析器消费的全部字节」提供共享密钥认证；不引入任何新依赖。

### 6.1 形态

段固定 132 字节，追加在文件最末：magic `PRSMSIGN`、段版本、算法、
`covered_len`、容器版本、条目数、chunk 数、`content_hash`、`entry_table_digest`、
以及覆盖段内前 100 字节的 keyed MAC。追加而非插入，因此既有 entry 偏移、目录记录、
chunk 表项逐位不变；无段容器与旧布局逐字节相同。

### 6.2 覆盖范围

`covered_len == 段起始偏移 == 文件长度 - 132`，即基础容器全部字节 + 紧随其后的所有
`PAP1` 补丁段字节。三个声明分别绑定：正文哈希（任何字节改动）、条目规范摘要
（按 guid 升序的 `guid ‖ raw_len ‖ payload_hash`，含补丁 upsert、排除 delete，
写读两侧同一路径重算）、以及 MAC（绑定段字段自身，防止范围声明被改写）。

### 6.3 多维质量评估

| 维度 | 现状 | 依据 |
|---|---|---|
| 性能 | 部分 | 无段容器零额外分配；range 后端挂载多 8 字节探测读；签名容器验签必然全量哈希一次（与既有的挂载摘要同阶，不额外分配正文副本） |
| 效果 | 满足 | 16+4 项测试：正确键通过、错键失败、段/正文逐字节穷举篡改失败、截断失败、范围伪造失败、外来自洽容器拼接失败 |
| 易用性 | 部分 | `finish_signed(key)` / `open_verified_signed(key)` 一对入口；默认值可直接用；无段容器的旧入口不变 |
| 易维护性 | 满足 | 段布局/覆盖范围/安全边界写在 `src/signature.rs` 模块文档；解析规范唯一（接受即重编码等价） |
| 易拓展性 | 满足 | 段版本 + 算法号 + flags 已预留；新算法只需新增算法号与一个 MAC 函数 |
| 易迭代性 | 满足 | 纯追加切片，`version/v0.1.0.md` 追加段落，无历史改写 |
| 健壮性 | 满足 | 全部 `Result`；声明了签名即 fail-closed；预算三项分配前检查；无静默降级 |
| 安全 | 部分 | BLAKE3 keyed MAC（共享密钥），**无非对称不可否认性**、无加密、无防重放；可被整段删除降级为仅哈希校验 |

### 6.4 关键取舍

- 选择 BLAKE3 keyed mode 而非 ed25519：workspace 内该 crate 没有非对称签名依赖，
  引入新依赖的成本与审计面大于本切片收益；代价是放弃不可否认性，已在模块文档与
  版本文档明确写出。
- 选择「尾段 + 显式要求签名入口」而非「改 header 标志位」：header 一动，
  `total_len`/偏移/既有校验全都要改，旧读取器也会拒绝新文件；尾段让无段容器
  逐位不变，代价是**可被整段删除**，故必须配合 fail-closed 入口使用。
- 覆盖范围取「解析器消费的全部字节」而非「payload 拼接」：前者可以用一次顺序
  摘要证明，且天然包含填充、补丁与目录，避免为「范围是否可证等」引入第二套布局。

### 6.5 未覆盖项

- 无密钥分发/轮换/吊销；无签名时间戳与防重放。
- 签名容器的 mmap 挂载走 range 路径（跳过 v2 目录快路径），比无签名容器多一次
  顺序哈希；如需恢复快路径需要让目录视图接受「容器体 < 映射长度」。
- `src/tests.rs`（3423 行）与 `src/patch.rs` 内的 `#[cfg(test)]` 测试属既有
  CODE_RULES §8.3 偏差，本次未迁移（仅按需修订其中一条请求序列断言）。
