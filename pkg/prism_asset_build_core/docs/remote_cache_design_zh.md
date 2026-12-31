# 构建产物远端缓存协议层（中文设计）

- 版本：v1（帧协议 `FRAME_VERSION = 1`）
- 适用引擎：Prism 次世代 AAA 引擎 · 资产构建子系统（`pkg/prism_asset_build_core`）
- 状态：**SHIPPED**（协议层 + 内存孪生已实现，`cargo test -p prism_asset_build_core --offline` 650 通过 / 0 失败）

## 1. 背景与缺口

`prism_asset_build_core` 已有内容寻址存储（`cas.rs`）、域分隔 BLAKE3 键（`hash.rs`）、
脏标记/图/波次执行（`dirty.rs`/`graph.rs`/`executor.rs`）、事务提交清单（`transaction.rs`）、
盘存与容量驱动 GC（`inventory.rs`/`gc.rs`）。这些都是**单机**能力：同一个产物在多台构建机上被
重复算了很多遍，没有任何跨机复用通道。

补这一层要解决的不是「网络能通」，而是**跨机复用不能把构建弄脏**：

- 对端可能给回被篡改 1 bit 的字节；
- 对端可能根本不持有该产物，或正在限流；
- 上传方可能把自己都没提交的半成品推出去；
- 一个失控的批次可能一瞬间占满带宽和句柄；
- 同一批产物在两台机器上必须规划出同一个顺序，否则缓存命中率不可复现。

因此本层是**协议 + 内存孪生**，不含真实网络 I/O：传输是注入的 trait，失败模式因此可穷举、可断言。

## 2. 范围

已实现（`src/remote_cache/`）：

| 文件 | 职责 |
| --- | --- |
| `remote_cache.rs` | 模块门面、公开再导出、`no_run` doctest |
| `frame.rs` | 规范帧编解码（探测/上传/下载 × 请求/响应）、校验和、非规范编码拒绝 |
| `transport.rs` | `RemoteCacheTransport` trait + `MemoryTransport` 内存孪生（真协议对端，可注故障/毒化/限流） |
| `committed.rs` | 提交清单门禁（`CommittedArtifacts` / `CommittedArtifactView`，复用 `RevisionStore::read_committed_manifest`） |
| `sink.rs` | `ArtifactSink` trait + 内存孪生 + `CasSink`（写入既有 CAS，二次校验哈希与长度） |
| `budget.rs` | 四维预算 `RemoteCacheBudget` + `BudgetLedger`（四维各自独立的检查与错误变体） |
| `report.rs` | `RefusalCause`（11 类）、`RemoteCacheStats`、`FetchReport`/`UploadReport` |
| `client.rs` | `RemoteCacheSession`：规划 → 准入 → 交换 → 校验 → 回退 |

明确**不做**（见 §10）：真实 socket/HTTP、重试与退避、分块传输与断点续传、多对端路由、
与 `executor.rs` 的自动接线（本层不改变既有执行器行为，只被调用）。

## 3. 帧格式

所有整数为**小端**。帧 = 20 字节头 + 载荷 + 32 字节尾。

| 偏移 | 长度 | 字段 | 约束 |
| --- | --- | --- | --- |
| 0 | 8 | `magic` = `PRISM-RC` | 不等即 `BadMagic` |
| 8 | 2 | `version` | `!= 1` 即 `UnsupportedVersion{found}` |
| 10 | 1 | `kind` | `1` 探测 / `2` 上传 / `3` 下载；其余 `UnknownKind` |
| 11 | 1 | `role` | `1` 请求 / `2` 响应；其余 `UnknownRole` |
| 12 | 4 | `reserved` | **必须为 0**；非零即 `ReservedNotZero`（未知字段永不静默忽略） |
| 16 | 4 | `payload_len` | `> 64 MiB` 即 `PayloadTooLarge`；与实到字节不符即 `LengthMismatch` |
| 20 | `payload_len` | 载荷 | 见下表 |
| 20+len | 32 | `trailer` | BLAKE3-256，`new_derive_key("Prism.AssetBuild.RemoteCache.Frame.v1")` 覆盖「头 + 载荷」 |

载荷布局（`L` 为 blob 字节数，`H` 为 32 字节内容哈希）：

| 帧 | 布局 | 载荷字节 | 线上字节 |
| --- | --- | --- | --- |
| 探测请求 | `key(32)` | 32 | 84 |
| 探测响应·未命中 | `key(32) + 0x00` | 33 | 85 |
| 探测响应·命中 | `key(32) + 0x01 + H(32) + len(8)` | 73 | 125 |
| 上传请求 | `key(32) + H(32) + len(8) + blob(L)` | 72+L | 124+L |
| 上传响应 | `key(32) + status(1)` | 33 | 85 |
| 下载请求 | `key(32)` | 32 | 84 |
| 下载响应 | `key(32) + H(32) + len(8) + blob(L)` | 72+L | 124+L |

`status`：`1` 已存储 / `2` 已存在（对端去重）。

### 3.1 规范性（拒绝非规范编码）

解码在解析完载荷后**重编码并逐字节比较**，不等即 `NonCanonical`。这是从编码器一侧保证「一种消息
只有一种字节表示」的兜底：即便将来某个字段解析放宽了，非规范表示也仍然进不来。

各字段的失败顺序是固定的：`TooShort` → `BadMagic` → `UnsupportedVersion` → `UnknownKind` →
`UnknownRole` → `ReservedNotZero` → `PayloadTooLarge` → `LengthMismatch` → `ChecksumMismatch` →
载荷解析（`MalformedPayload` / `UnknownUploadStatus`）→ `NonCanonical`。

### 3.2 为什么编解码**不**校验 blob 的哈希

编解码只校验「blob 长度 == 载荷里声明的 `len`」，**不校验摘要**。理由：一个被毒化的对端必须能够
被**表示**成一条规范帧——那正是攻击/故障的形状；如果编解码层就拒掉它，客户端的内容校验就永远
测不到，而真实网络里对端不会因为我们不接受就不发。摘要是**客户端**的判断，见 §4。

## 4. 内容寻址与完整性

- 远端键 = 产物 `ArtifactKey`（`hash.rs` 的 BLAKE3 域分隔键），不使用路径或名字；
- 期望字节由**已提交清单**给出（`ArtifactListing{content_hash, byte_len}`），不是由对端声明决定；
- 下载后客户端做三道校验，任一失败即拒绝且**不写本地**：
  1. 回包 `key` 与请求一致、回包 `listing` 与已提交 listing 完全相等；
  2. `bytes.len() == listing.byte_len`；
  3. `BLAKE3(bytes) == listing.content_hash`（重算）；
- 通过后再交给 `ArtifactSink`，sink **自己再算一遍**哈希与长度（冗余是故意的：将来改客户端不能把
  sink 变成「信调用方」的洞）。`CasSink` 最终写入既有 CAS，与本地构建共享同一 blob 命名空间。

「篡改 1 bit 被拒」的证据（`text/integration/remote_cache_protocol.rs`）：

- `every_single_bit_mutation_is_refused`：对一条 148 字节的规范帧，**148 × 8 = 1184** 个单 bit 变体
  全部被拒（魔数/版本/kind/role/reserved/长度/载荷/尾部校验各段都覆盖）；
- `one_bit_tampered_download_is_refused_and_writes_nothing`：对端谎报正确 listing、实际少 1 bit，
  客户端分类为 `IntegrityFailure`，内存 sink 逐位不变（`sink.is_empty()`）。

## 5. 提交清单门禁

上传与下载都要求产物在**已提交清单**里：

- `CommittedArtifacts::from_manifest(&Manifest)` 按 `AssetId` 升序索引，同一 key 取**首次出现**的
  listing（两个资产指向同一产物是合法的去重，不是错误）；
- `CommittedArtifacts::read_committed(root, revision)` 只读调用
  `RevisionStore::read_committed_manifest`：不打开 store、不建目录、不做 journal 恢复；prepare-only
  的 revision 不会被当成已提交；
- 门禁在**任何交换之前**执行：未提交的 key 一次都不上线，计 `NotCommitted`，报告里可见；
- 上传侧还有第二道：本地字节必须与已提交 listing 相等（长度 + 摘要），否则 `DescriptorMismatch`。

为什么要这道门：未提交的产物可能是被打断的构建的半成品；把它推给别的机器，等于把一次失败
广播成多台机器的失败，且难以回溯。

## 6. 本地回退与失败分类

原则：**任何远端问题都不阻断构建**，一律降级本地，但**逐类计数**，不静默吞掉。

| 分类 | 触发 | 是否中止本批 |
| --- | --- | --- |
| `RemoteUnavailable` | 对端不可达 | 是 |
| `Timeout` | 超过期限 | 是 |
| `Throttled` | 对端限流，请求未执行 | 是 |
| `IntegrityFailure` | 帧校验失败 / 摘要或长度不符 | 否（逐产物） |
| `NotCommitted` | 产物不在已提交清单 | 否 |
| `DescriptorMismatch` | 对端 listing / 回显 key 与已提交描述冲突 | 否 |
| `BudgetExceeded` | 四维预算任一超限 | 是 |
| `LocalSinkFailure` | 本地 sink 拒绝（已校验过的）字节 | 否 |
| `AmbiguousInput` | 同一批上传里同一 key 出现两次 | 是（整批） |
| `RemoteDeclined` | 对端回了合法但拒绝的消息 | 否 |
| `Unencodable` | 产物超出单帧载荷上限 | 否 |

「中止本批」= 后续产物直接记 `NotAttempted`，不再打对端。**限流与超时**中止是有意的：
对已经表态不可用的对端继续压请求，只会把一次降级放大成一次事故。

计数落在 `RemoteCacheStats.refusals: [u64; 11]`，索引由 `RefusalCause::index()` 固定，**无 HashMap**，
`Display` 输出形如
`remote-cache requests=2 ... refusals=1 remote-unavailable=0 timeout=0 ...`，可直接进构建日志。

## 7. 预算与背压

四维互相正交，任何一维超限都在**副作用之前**拒绝：

| 字段 | 约束什么 | 单位 |
| --- | --- | --- |
| `max_in_flight` | 一批同时进行的交换数 | 次 |
| `max_bytes` | **单个**交换单方向的最大字节 | 字节 |
| `max_requests` | 一个 session 累计交换数 | 次 |
| `max_total_bytes` | 一个 session 累计双向字节 | 字节 |

口径：

- 一次 fetch 一个已提交 key = 探测 + 下载 = **2 次交换**；
- 单次成本按「请求实际字节 + 应答**上限**」计算：探测 `84 / 125`（命中应答更大，取命中），
  下载 `84 / 124+L`，上传 `124+L / 85`；
- `BudgetLedger::admit_batch` 对**整批**做四维检查（顺序：in_flight → 单次字节 → 请求数 → 总字节），
  全部通过才允许第一次交换；`charge` 逐次再检查一次并**先验后加**，所以被拒的 charge 不改变 `usage`；
- 零值 = 配置错误（`RemoteCacheConfigError`），不是「无限」：忘了设上限必须被告知，而不是静默放开。

「四维各减一」的实测边界（测试 `each_budget_dimension_refuses_at_boundary_minus_one`，
对 17 字节产物 `budgeted artifact`）：

| 维度 | 恰好够（通过） | 减一（拒绝） |
| --- | --- | --- |
| `max_in_flight` | 2 | 1 |
| `max_bytes` | 141 | 140 |
| `max_requests` | 2 | 1 |
| `max_total_bytes` | 434 | 433 |

被拒时断言：`aborted == BudgetExceeded`、每个产物 `NotAttempted`、`peer.exchanges() == 0`、
`peer.snapshot()` 逐位不变、`sink.is_empty()`、`session.usage()` 仍为 0。

## 8. 确定性论证

- **全序**：请求 key 一律 `sort_unstable()` + `dedup()`；上传按 `(key, 原下标)` 稳定排序，
  相同输入得到相同顺序；报告 `items` 与计划 `steps` 都按该顺序产出。
- **无哈希迭代序**：所有映射都是 `BTreeMap`/`BTreeSet`（`ArtifactKey` 派生了 `Ord`）；
  拒绝计数是定长数组 + 固定索引。
- **无时钟、无随机**：本层不读系统时间、不取随机数、不依赖线程调度；「超时」由注入的 transport
  返回 `Timeout` 表示，而不是自己计时。
- **规划是纯函数**：`plan_fetch` 只依赖 `(keys, committed, budget)`，两次调用返回相等的
  `ExchangePlan`；`canonical_bytes()` 把 plan 压成字节串（`purpose` 标签 + key + 双向字节），
  使「两次规划逐字段相同」可以在字节层断言。
- 同输入的两个 session（相同预算）与两个等价孪生（相同存储）产出的 `FetchReport`、sink 快照、
  对端快照三者相等——由 `planning_and_fetching_twice_is_field_identical` 断言，且输入 key 顺序
  故意反转，验证「批处理与调用方顺序无关」。

## 9. 实测数字

- 基线（改动前）：`cargo test -p prism_asset_build_core --offline` → **618 通过 / 0 失败**。
- 改动后：**650 通过 / 0 失败**，43 个测试目标；新增 31 个集成测试 + 1 个模块 doctest
  （`618 + 31 + 1 = 650`）。
- 新测试文件单跑：`cargo test -p prism_asset_build_core --offline --test remote_cache_protocol`
  → **31 通过 / 0 失败**（约 4.5 s）。
- `cargo fmt -p prism_asset_build_core --check` → 零 diff。
- `cargo clippy -p prism_asset_build_core --all-targets` → 新增文件（`src/remote_cache*` 与
  `text/integration/remote_cache_protocol.rs`）**零告警**；crate 既有 700+ 条告警未触碰。
- 代码量：`src/remote_cache*` 2752 行（8 个文件），测试 1006 行。

覆盖到的测试主题（31 项）：规范往返、单 bit 全枚举、全前缀截断、未知版本/kind/role/reserved/
长度/超上限、载荷级非法（presence 字节、未知 status、blob 长度自相矛盾）、1 bit 毒化下载被拒、
短 body 被拒、CAS 落盘、sink 二次校验、四类传输故障分类、应答被改字节分类、未命中不是错误、
对端 listing 冲突、未提交产物（读/写两侧）、上传字节与清单冲突、重复上传、同批重复 key、
四维边界减一、零值配置错误、跨批累计、两遍规划一致、清单顺序无关、缺失 revision 报错、
收窄的提交视图、超帧产物、`payload().key()` 与线上字节一致。

## 10. 未完成边界（PLANNED，如实列出）

1. **真实网络传输**：只有 `RemoteCacheTransport` trait 与内存孪生；HTTP/2、TLS、连接池、
   多对端路由均未实现。接入时只需实现该 trait，协议层无需改动。
2. **重试与退避**：当前一次失败即降级（限流也立即中止）。指数退避、`Retry-After` 解析、
   熔断状态机未做。
3. **分块与大产物**：单帧载荷上限 64 MiB，超过即 `Unencodable`；没有分块、流式、断点续传。
4. **实际字节 vs 预算口径**：`max_bytes`/`max_total_bytes` 按「应答上限」记账。恶意对端仍可能
   发来比上限更大的**应答**（客户端无法预知），此时解码按 64 MiB 上限兜住，但记账不会回补；
   即「预算约束的是客户端请求的与预期的，不是对端实际发的」。这是一处已知的度量偏差。
5. **上传并发**：一批上传是顺序交换，`max_in_flight` 实际只校验「一批的规模」；真正的并发调度器
   未实现（顺序执行是确定性的前提）。
6. **与执行器接线**：`executor.rs` 不知道远端缓存的存在。要拿到真实收益，还需要在波次调度里
   「先查远端 → 未命中再本地执行 → 上传」，这属于执行器行为变更，本次刻意不做。
7. **持久化**：对端索引、命中率统计、跨进程复用都没有落盘；`MemoryTransport` 仅用于测试与仿真。
8. **鉴权与租户隔离**：协议里没有身份字段，假定在对端/网关层解决。
9. **sink 原子性**：`CasSink` 依赖 CAS 自身的写入原子性；本层不保证「下载中断不留垃圾」
   （CAS 的 `put` 语义由 `cas.rs` 负责）。
10. **文档/边界**：`MalformedPayload` 的 11 类具体触发文案未逐条写进本文件，仅按失败类别归类。

## 11. 多维质量评估

| 维度 | 现状 | 依据与取舍 |
| --- | --- | --- |
| 性能 | 部分满足 | 热路径（编解码）零分配除输出 `Vec`；无锁、无 `unsafe`、无 panic 路径；单 bit/前缀枚举是 O(n) 的测试，不在生产路径。**取舍**：顺序交换牺牲吞吐换确定性；不追求零拷贝（帧即复制），因为协议层先要可证明正确。 |
| 效果 | 满足 | 内容寻址 + 三道校验 + sink 二次校验；1 bit 篡改、截断、非规范编码、listing 冲突全部有测试证据。错误方向一致：宁可拒，不可错。 |
| 易用性 | 部分满足 | 门面再导出 40+ 项，`RemoteCacheBudget::UNLIMITED` 有默认值；模块级 `no_run` doctest 演示最小用法。**不足**：没有面向调用方的 `cached_fetch(keys)` 组合函数，接入方要自己组装 session/transport/sink。 |
| 易维护性 | 满足 | 一文件一职责（帧/传输/门禁/sink/预算/报告/会话）；注释只讲 why（为什么编解码不校验摘要、为什么零值不是无限、为什么限流要中止）；无 `std::sync`、无全局状态；核心可 `no_std`（仅 `Path` 与 `Error` 用 `std`）。 |
| 易拓展性 | 满足 | 新传输 = 实现一个方法；新失败分类 = 加一个 `RefusalCause` 变体 + `index()`/`as_str()` 两项（编译期强制穷举）；帧版本号与 reserved 字段给了显式升版路径（旧端拒绝而非误读）。 |
| 易迭代性 | 部分满足 | 协议版本号 + 失败顺序固定，允许后续加帧类型；**不足**：帧格式变更需要同时改 §3 表格与本层常量，没有生成式 schema，也没有 `version/` 增量文档。 |
| 健壮性 | 满足 | 全 `Result`，无 `unwrap/expect/panic!/todo!`；11 类失败逐类计数；被拒批次对端与本地状态逐位不变（有断言）；确定性有专门测试。**取舍**：`RefusalCause::RemoteDeclined` 不复用 I/O 错误串，sink 层只保留静态原因，牺牲少量诊断信息换取可 `Copy` 的错误类型。 |
| 安全 | 满足 | `unsafe_code = deny`，本层无 `unsafe`；所有输入（魔数/版本/长度/上限/presence/status）先校验后使用；长度上限 64 MiB 挡住「声明长度诱导分配」；`ReservedNotZero` 保证未知字段不被静默忽略（防降级攻击面）。**未覆盖**：无鉴权、无速率限制签名、无对端身份校验（见 §10.8）。 |

取舍记录（§12.1 要求）：

1. **偏向确定性，牺牲吞吐**：顺序交换、全序排序、无时钟/随机，宁可慢也不允许两台机器规划出不同顺序。
2. **偏向「可表示」而非「可接受」**：编解码允许毒化帧存在，把拒绝权留在客户端；代价是客户端必须
   永远做校验（已用 sink 二次校验兜住）。
3. **偏向显式失败，牺牲静默容错**：零值预算报配置错误、未知字段报错、未知版本报错；
   代价是升级路径更严格，需要显式协商。
4. **已知未覆盖**：见 §10 十条，按「网络 → 重试 → 分块 → 执行器接线 → 持久化 → 鉴权」顺序迭代。

## 12. 引用

- 帧与常量：`src/remote_cache/frame.rs`（`FRAME_MAGIC`、`FRAME_VERSION`、`FRAME_OVERHEAD_BYTES`）
- 预算：`src/remote_cache/budget.rs`（`RemoteCacheBudget`、`BudgetLedger::admit_batch`）
- 会话：`src/remote_cache/client.rs`（`RemoteCacheSession::{plan_fetch, fetch, upload}`）
- 证据：`text/integration/remote_cache_protocol.rs`（31 项）
- 相关设计：`cache_gc_design_zh.md`（容量与回收）、`incremental_rebuild_design_zh.md`（增量与事务）
