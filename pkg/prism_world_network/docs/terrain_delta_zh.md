# 地形几何 revision 复制（`src/terrain_delta.rs`）

本模块把「服务端改了地形高度场」这件事变成一条可校验、可幂等、可降级的增量复制通道。
它不重写驱动、不依赖 `prism_world_terrain` crate，只在自己的 crate 内用纯数据结构承载
tile 键、版本与逐格高度增量，因此不会造成 crate 环。

坐标与量纲沿用地形侧口径：样本索引 `[x, y]`，行主序位置 `y * grid + x`，高度是
**毫米整数**（`i64`），版本是 authority 单调递增的 `u64`。tile 键 `(face, level, x, y)`
与 `prism_world_terrain::TileKey` 字段一一对应，但在这里独立定义，避免网络层反向依赖
地形 crate。

## 破坏性变更

本轮项目口径是「尚未发布，不需要兼容旧 abi」，所以下面的变更是允许的，但必须显式记录：

1. **新增 wire kind 7**。`wire.rs` 的 `KIND_TERRAIN = 7` 占用了此前「未定义」的编号。
   在此之前 kind 7 会被 `decode_packet` 判为 `WireCodecError::InvalidMessageKind(7)`；
   现在它会被解析为 `WorldMessage::Terrain`。既有测试
   `text/unit/wire_boundary_tests.rs` 里「非法 kind 矩阵」原先用 `7` 作为第一个未分配
   编号，已改为 `8`（唯一改动，断言语义不变：仍然断言「未分配的 kind 被拒绝」）。
2. **`WorldMessage` 增加 `Terrain(TerrainFrame)` 变体**。`WorldMessage` 是 `pub` 且非
   `non_exhaustive`，任何对该枚举做穷尽 `match` 的下游代码需要新增一臂。crate 内唯一的
   穷尽匹配点 `session::validate_outgoing` 已同步补齐。
3. **`WireCodecError` 增加 `Terrain(TerrainError)` 变体**。同上，穷尽匹配需要一臂。
4. **`TerrainState::apply` 的原子性契约**：一旦某条 delta 里任何一个 tile 被拒绝，整条
   delta 零改动。依赖「部分写入」的下游（目前不存在）需要改为逐 tile 调用。
5. **协议版本 `TERRAIN_PROTOCOL_VERSION = 1` 是首版**，`TERRAIN_LEGACY_PROTOCOL_VERSIONS`
   为空：旧帧不会被容忍，读到非 1 版本一律 `UnsupportedVersion`。这是有意的——从未发布
   过，保留兼容分支只会制造无法测试的死代码。

迁移指引：只消费 `WorldMessage::Delta` / `Residency` / `SceneTree` 的下游无需改动；
若存在 `match message { ... }` 的穷尽匹配，补一臂
`WorldMessage::Terrain(frame) => ...`（复制发布走 `authorize_replication_publish`，
重同步请求不走）。

## 1. 敌人模型与总约束

敌人不是「恶意客户端」而是**不可靠的复制链路**：

- **丢帧**：一帧地形增量可能在传输中丢失；没有显式路径时客户端只能整块 cell 重拉。
- **重复/乱序**：可靠会话的重传与多路径投递会让同一条增量到达两次或乱序到达。
- **半途截断**：UDP 分片、缓冲区上限、连接中断都会产生前缀截断的帧。
- **位翻转**：链路层 CRC 之外仍可能有未检出的单 bit 损坏。
- **版本漂移**：服务端对同一 tile 连改两次，客户端只收到后一次的增量，base 对不上。
- **放大攻击面**：一个 60 字节的请求不能被回答成 8 KiB 的整 tile 全量，否则复制层自身
  成为放大源。

对应六条总约束（全部在代码里 fail-closed 实现）：

1. **按 tile 收敛**：版本门槛以单个 tile 为单位，不匹配只重同步这一类 tile。
2. **原子应用**：先全部校验（区间、版本单调、CRC、长度、预算），再一次性写入。
3. **幂等或显式拒绝**：重复投递幂等（`AlreadyCurrent`），回退显式拒绝（`Stale`）。
4. **确定性**：同输入两次编码逐字节相同；解码后重编码等于输入。
5. **预算 fail-closed**：任何维度超限都 `Err`，绝不静默截断。
6. **放大记账复用既有分类**：不新开 `ResponseClass`，用 `Resync` / `ChunkRetransmit`。

## 2. 帧与记录布局

### 2.1 传输层

`wire.rs` 用 `KIND_TERRAIN = 7` 承载 `WorldMessage::Terrain(TerrainFrame)`。传输包头仍是
共用的 34 字节（magic 4 + version 1 + session 16 + sequence 8 + kind 1 + len 4），所以
kind 字节在 offset 29。payload 就是下面的地形帧。

挂进 `session_driver` 的帧循环时，建议在帧前加一个 datagram tag：驱动已经用 `1`
（场景树）、`2`（驻留）、`3`（撤销），地形取 `TERRAIN_FRAME_TAG = 4`。这个常量放在帧
旁边而不是驱动里，避免两边漂移。

### 2.2 帧信封（`PWG1`）

两种帧共用信封：magic `b"PWG1"` 4 字节 + version 1 字节 + kind 1 字节。
`PWT1` 是场景树、`PWR1` 是驻留集合，`PWG1` 是地形，三个命名空间互不干扰。

- `KIND_DELTA_CHUNK = 1`：分块增量，帧体委托 `delta_common::encode_chunk`，布局为
  header 38 + payload + CRC32 4（复用既有骨架，`MAX_TERRAIN_CHUNKS = 64`）。
- `KIND_RESYNC_REQUEST = 2`：**自写**帧，因为共享的 `encode_resync` 只有 18 字节且只带
  一个 `u64`，承载不了 tile 列表。布局：

  ```
  magic 4 | version 1 | kind 1 | have u64 8 | count u16 2 | key × count (10 字节/个) | crc32 4
  ```

  空列表即「重同步全部」，帧长 `TERRAIN_RESYNC_OVERHEAD (20) + 10 × count`。

### 2.3 body 与 tile 记录

```
body = count u16 | record × count         (count 严格升序，重复即 DuplicateTile)
record = key(10) | base_version varint | target_version varint | grid varint
       | flags u8 | [span header] | value × span.samples()   (zigzag varint, 毫米)
```

- `key` 定宽 10 字节：face u8 + level u8 + x u32 + y u32。定宽的理由是 tile 键**不可压缩**
  且必须能独立定位——varint 化反而让最坏情形更差、且让「先定位后校验」变难。
- `base_version == 0` 即**全量替换**：不写 span 头，`values` 是 `grid²` 个绝对高度。
  这样「全量」不需要额外 flag 位，也不可能与「增量的 base 恰好为 0」混淆——增量禁止
  base 为空（`IncrementalWithoutBase`），两种记录在语法层就互斥。
- `span` 只有增量才写：tag 1 字节 + 矩形（4 个 varint 的 `min`/`max`）或 run 列表
  （count + 每个 run 的 `y`/`start`/`len`）。矩形适合「一片方形下切」，run 列表适合
  「沿等高线的窄条」；两种形状都只描述**确实变化的样本**，不会因为 tile 大而变贵。
- `flags` 的 bit0 是 `FLAG_UNDO_AVAILABLE`（authority 保留了精确前像，可用于撤销），
  其余位保留且**必须为 0**，否则 `ReservedFlags`。前像字节本身不在 wire 上，它属于
  authority 侧的 `HeightfieldEditStore`；wire 只复制「能不能撤销」这一位事实。

## 3. 版本门与幂等规则

`gate_tile(held, base, target) -> TerrainTileGate`，**分支顺序就是规则**：

| # | 条件 | 判定 | 理由 |
|---|------|------|------|
| 1 | `held == target` | `AlreadyCurrent` | 重复投递是常态，幂等比报错更有用；写零字节 |
| 2 | `held > target` | `Stale` | 回退会让客户端与 authority 在**字节**上分歧，不只是延迟 |
| 3 | `base` 为空 | `Apply` | 全量可从任意旧态（含「什么都没有」）安装 |
| 4 | `held == base` | `Apply` | 增量基线匹配 |
| 5 | 其它 | `RequiresFull` | 增量放不进去，改要这一类 tile 的全量 |

**选「幂等」还是「显式拒绝」？两者都要，按语义分工**：

- 重复（`held == target`）→ **幂等**。可靠会话可能把同一条 chunk 交两次，把它当错误会
  让链路层的一次重传变成一次断连。返回 `AlreadyCurrent` 而不是 `Err`，`apply` 计入
  `unchanged`。
- 乱序/回退（`held > target`）→ **显式拒绝**（`Stale`）。回退写入会让客户端持有一份
  authority 已经不认的地形，后续所有增量都对不上 base，最终只能整场景重拉——比拒绝更糟。
- 重叠增量（同一 tile 在同一条 delta 里出现两次）→ **显式拒绝**（`DuplicateTile`），
  因为「后写覆盖先写」会静默丢掉一次编辑；构造期就拒绝，`NotCanonicalTile` 负责乱序。

`Stale` 与 `RequiresFull` 都通过 `TerrainError::TileRefused { key, gate }` 上报，gate 里
带着 `held`/`base`/`target`，客户端据此发 `TerrainResyncRequest`。

## 4. 原子应用

`TerrainState::apply(&delta)` 的两段式：

1. **校验段**：`delta.validate(budget)` → 逐 tile 算 `gate_tile` → 检查 grid 一致
   （`GridMismatch`）→ 逐样本 `checked_add`（`HeightOverflow`）。所有结果先落到局部的
   `staged: Vec<(key, HeldTile)>`，**一个字节都不写进 `self.tiles`**。
2. **提交段**：全部成功后按顺序 `insert`。

任何一步失败都返回 `Err`，`self.tiles` 与 `fingerprint()` 完全不变——测试用
`apply_is_all_or_nothing_when_one_tile_is_refused`、`apply_refuses_a_grid_change_atomically`、
`apply_refuses_an_overflowing_height_atomically` 三条用例锁住这个性质，每条都在失败前后
比对 FNV-1a 指纹。

`apply` 返回 `TerrainApplyReport { applied, unchanged, samples }`；`is_noop()` 表示这条
delta 一个字节都没写（全部 `AlreadyCurrent`）。

## 5. 按 tile 重同步与收敛

`TerrainResyncRequest { have: u64, tiles: Vec<TerrainTileKey> }`：

- `tiles` 为空 = 全量重同步（`is_all()`），用于握手或版本彻底不可信时的兜底。
- 非空 = 只要这几块。构造与解码都要求键严格升序（`binary_search` 查找），保证同一请求
  只有一种编码。
- 服务端收到后，为每个列出的 tile 生成 `TerrainTileChange::full(...)`（base 为空），
  客户端 `gate_tile(None|Some(old), ZERO, target) == Apply` 直接安装。

收敛路径因此是**局部**的：一块 tile 漂移只花一块 tile 的字节，其它 tile 的增量照常。
这也是本切片相对「重新拉整块 cell」的核心改进——cell 可能包含几十块 tile。

## 6. 预算与放大

`TerrainBudget { max_message_bytes, max_tiles, max_samples, max_grid, max_delta_ratio }`：

| 常量 | 值 | 说明 |
|------|----|------|
| `DEFAULT` | `(64 KiB, 1024, 1<<20, 512, 1/4)` | 常规会话 |
| `TRANSPORT_CEILING` | `(MAX_TRANSPORT_PAYLOAD, 65535, 1<<22, 4096, 1/1)` | wire 解包上限 |

`TerrainBudgetKind` 是 5 个既有维度（Message / Tiles / Samples / Grid / Chunks），
**没有新增比例维度**：比例违规是 `DeltaRatioExceeded { key, changed, total, ratio }`，
不是预算维度。

**关键设计：比例是发送方策略，不是 wire 有效性。** `validate` 只查硬上界（grid、样本数、
长度），不查比例；`check_increment_ratio` 单独给发送方用。理由是接收方无法区分「authority
发了一笔很大的合法增量」和「authority 发错了」——把它当畸形消息拒绝会让客户端永久无法
收敛。所以：

- `plan_tick` 先 `check_increment_ratio`，超比例的增量**不截断**，而是塞进
  `TerrainTick::downgraded` 并把该 tile 从本帧剔除；authority 收到 `downgraded` 后对这些
  tile 改发全量。
- 帧仍然超限（例如全量本身就超 `max_message_bytes`）→ `MessageTooLarge`，整条拒绝。

放大记账**复用既有 `amplification.rs`**，没有新开 `ResponseClass`：

- `class_for(delta)`：含任一全量 tile → `ResponseClass::Resync`；全是增量 →
  `ResponseClass::ChunkRetransmit`。
- 发送前 `guard.admit(class, bytes)`，被拒即 `TerrainError::Amplification(_)`，**整条回复
  不发**（不是发一半）。credit 由 `note_request` 记入（入站 resync 请求的编码字节数）。

`TerrainTickPlanner` 保存「客户端持有什么」的信念（`BTreeMap<TerrainTileKey, version>`），
所以已经到达 target 的 tile 直接从本帧剔除，而不是发一条全零增量的冗余补丁。

## 7. 确定性

- **同输入两次编码逐字节相同**：所有长度前缀都是显式写死的，没有 HashMap 迭代序，
  tile 列表排序后落盘，span 形状由调用方给定且原样写出。
- **解码后重编码等于输入**：`decode_body` 末尾用 `Self::new` 复验（升序、逐 tile 校验），
  因此解码产物一定处在规范形式上；`read_varint` 拒绝非最小编码
  （`NonCanonicalInteger`），保证同一数值只有一种字节表示。
- **定宽 vs 压缩的分工**：tile 键定宽（10 字节）——它不可压缩且要能 O(1) 定位；版本、
  grid、span 坐标、样本值全部 varint/zigzag——它们是窄值域整数，最小编码收益最大。
  这个分工是「若某字段不适合压缩就保持定宽」的落地，理由写在 §2.3。
- **高度用 `i64` 不窄化**：窄化到 `i32` 会在极端地形静默截断，而截断的地形是不可恢复
  的数据损坏。`checked_add` 溢出 → `HeightOverflow`。

## 8. 诊断计数

| 出口 | 字段 | 用途 |
|------|------|------|
| `TerrainApplyReport` | `applied` / `unchanged` / `samples` | 客户端：这次真正写了多少 |
| `TerrainTick` | `frames` / `class` / `downgraded` / `skipped` / `samples` / `bytes` | 服务端：这一帧发了什么、记到哪个类、哪些 tile 要改发全量 |
| `TerrainError::as_str` | 38 个稳定小写名 | 日志与指标标签；取值是稳定契约，供 metrics 侧直接打点 |
| `TerrainTileGate::as_str` | `apply` / `already_current` / `stale` / `requires_full` | 版本门命中分布 |

`downgraded` 与 `skipped` 分开：前者是「本可以发但超比例，改全量」，后者是「对端已到
目标，什么都不用发」。混在一起会让「降级率」指标失去意义。

## 9. 测试与证据（真实输出）

`pkg/prism_world_network/text/unit/terrain_delta_tests.rs`，38 个 `#[test]`，按 §8.3
方案 2 由 `#[cfg(test)] #[path = "../text/unit/terrain_delta_tests.rs"] mod terrain_delta_tests;`
挂载。

```
cargo test -p prism_world_network --offline            -> 276 passed / 0 failed (+1 doctest)
cargo test -p prism_world_network --features crypto --offline -> 297 passed / 0 failed (+1 doctest)
cargo fmt -p prism_world_network -- --check            -> 退出 0
cargo clippy -p prism_world_network --offline          -> 本模块 0 告警
```

（crate 内剩余 10 条 clippy 告警全部在未触碰的 `server_mesh.rs`，另有
`prism_world_persist` / `prism_world_stream` 各 1 条既有 `doc_markdown`。）

### 9.1 编码体积实测

定宽基线 = tile 键 10 + base 8 + target 8 + grid 4 + flags 1 + 矩形 span 16 + 每样本 8。

| 场景 | 本编码 | 定宽基线 | 倍率 |
|------|--------|----------|------|
| 混合 delta（增量 4/16 + 全量 grid4） | 55 B | 254 B | 4.6× |
| 全量 grid8（64 样本） | 120 B | 559 B | 4.7× |
| 全量 grid16（256 样本） | 504 B | 2095 B | 4.2× |
| 全量 grid32（1024 样本） | 2040 B | 8239 B | 4.0× |
| 增量 1 样本（grid32） | 22 B | 8239 B | 375× |
| 增量 run 24 样本（grid32） | 45 B | 8239 B | 183× |
| 增量 rect 8×8=64 样本（grid32） | 85 B | 8239 B | 97× |
| 增量 rect 32×4=128 样本（grid32） | 149 B | 8239 B | 55× |

结论两条：（1）相对定宽基线稳定 **4.0–4.7×**；（2）增量的成本由**变化量**决定而非 tile
大小——同样一块 grid32 的 tile，1 个样本 22 字节、1024 个样本 2040 字节，前者是后者
的 **1/93**。这正是本切片替代「重拉整块 cell」的价值来源。

分片：grid32 全量 2040 字节的 body，在 `max_chunk_body = 64` 时切成 **32 帧**、
`1024` 时 **2 帧**、不限时 **1 帧**；`MAX_TERRAIN_CHUNKS = 64` 是被实测覆盖的硬上界
（`chunk_count_ceiling_is_enforced` 用「一字节一片」触发 `InvalidChunkCount`）。

### 9.2 损坏域实测

对 55 字节 body（440 bit）与 97 字节帧（776 bit）做穷举：

| 变换 | 规模 | `Err` | 解出但与原文不同 | 解出且等于原文 |
|------|------|-------|------------------|----------------|
| body 逐 bit 翻转 | 440 | 260 | 180 | **0** |
| body 全部真前缀截断 | 55 | 55 | 0 | **0** |
| frame 逐 bit 翻转 | 776 | 776 | 0 | **0** |

frame 的 776 个单 bit 翻转全部被 CRC 拒绝，因为帧尾校验覆盖整个帧（含 header）。
body 的 180 个「解出但不同」集中在样本值区：那里必然解出*某个* `i64`，破坏检测依赖外层
帧 CRC，而不是逐值校验——这是分层的正常分工，不是漏洞：**帧永不接受一个被改过的 body**。
另有 `random_mutations_are_refused_or_change_the_value` 用 seeded xorshift64\* 对 body 与
frame 各做 512 次 1–3 bit 随机变异，全部满足「`Err` 或值不同」。

## 10. 未覆盖边界（明确不声称的能力）

1. **不复制前像字节**。`FLAG_UNDO_AVAILABLE` 只表示「authority 那边能撤销」，撤销所需的
   `before` 快照留在 `HeightfieldEditStore`。跨进程撤销仍要走 authority 侧接口。
2. **不依赖也不链接 `prism_world_terrain`**。`TerrainTileKey` 是独立定义的结构等价体；
   两者之间没有 `From` 实现，转换由调用方做（避免 crate 环）。
3. **只复制高度标量**。材质、法线、水面、植被都不在本通道，它们需要各自的记录形状。
4. **没有拥塞控制与重传调度**。`plan_tick` 只回答「本帧该发什么」，何时发、发几次、
   丢了怎么办属于传输层与 `session_driver`。
5. **没有跨 tile 的联合语义**。每个 tile 独立过版本门；一条 delta 里任一 tile 被拒会导致
   整条被拒（原子性），但不存在「多 tile 一起回滚到某个共同版本」的概念。
6. **客户端状态不持久化**。`TerrainState` 在内存里，重连后从空开始，靠全量重建。
7. **grid 上界由预算决定**（`max_grid`，默认 512），不是协议常量；协议层只保证
   `grid != 0`。
8. **`TERRAIN_LEGACY_PROTOCOL_VERSIONS` 为空**：没有向后兼容层，见「破坏性变更」。

## 11. 决策记录

1. **wire kind 取 7**（`1..=6` 已占用），而不是复用 `KIND_DELTA`。复用会让 payload 里再
   分一次派，且让「地形帧」与「场景帧」共享一个 kind 的语义歧义。
2. **magic 用 `PWG1`**，与 `PWT1`（场景树）、`PWR1`（驻留）并列，避免跨协议的帧被误读。
3. **`base_version == 0` 表示全量**，不引入独立 flag。少一个状态位就少一个非法组合；
   并用「增量禁止空 base」把两种记录在语法层分开。
4. **重复投递幂等、回退显式拒绝**（§3）。两个方向的风险不对称：幂等错了只是重复写相同
   字节，回退错了会让整个 tile 永久对不上。
5. **比例作为发送方策略而非 wire 有效性**（§6）。原因见 §6：接收方无法判断「大增量」
   是合法编辑还是错误，把它当畸形会制造无法收敛的客户端。
6. **复用 `ResponseClass`**。新开一类会绕过既有预算曲线，并让「总放大」统计出现盲区。
7. **tile 键定宽、数值 varint**（§7）。定宽键换来 O(1) 定位与可预测的最坏长度。
8. **高度用 `i64`**。`i32` 的窄化在极端地形会静默截断，属于不可恢复的数据损坏。
9. **自写 resync 帧**而不是扩共享骨架。共享 `encode_resync` 只有 18 字节且语义是「一个
   `u64` 水位」，扩它会同时改掉场景树与驻留的帧格式。
10. **`plan_tick` 的 class 按过滤后的 delta 算**。被跳过的全量 tile 不该把这一帧记到
    `Resync` 预算上，否则「跳过」反而更贵。

## 12. 多维质量评估

| 维度 | 现状 | 依据 / 取舍 |
|------|------|-------------|
| 性能 | 满足 | 增量成本随变化量而非 tile 大小：grid32 上 1 样本 22 B vs 全量 2040 B（1/93）；全量相对定宽基线 4.0–4.7× |
| 效果 | 满足 | 版本门 5 分支全表覆盖；`RequiresFull` → 按 tile 全量 → 客户端收敛的路径有端到端用例；重复投递零字节写入 |
| 易用性 | 部分 | 对外是 `gate_tile` + `TerrainState::apply` + `plan_tick` 三个入口，语义直白；但挂进帧循环仍然要调用方自己加 `TERRAIN_FRAME_TAG` 并 push 队列，没有一行式 helper |
| 易维护性 | 满足 | 2851 行含全量 `///`，无 `unwrap`/`panic`/`unsafe`；帧骨架复用 `delta_common`，CRC/分块/装配只有一份实现 |
| 易拓展性 | 满足 | 新记录形状只需加 span tag；`TerrainBudget` 的维度是数据而非分支；协议版本走 `Envelope.legacy_versions` |
| 易迭代性 | 部分 | 版本号与 legacy 列表是常量，加兼容版本要改常量并补测试；`TERRAIN_PROTOCOL_VERSION = 1` 目前无历史包袱，迭代成本最低，但一旦发布就会开始累积 |
| 健壮性 | 满足 | 440/776 个单 bit 翻转、55 个前缀、1024 次随机变异全部 `Err` 或值不同，0 次静默接受；原子应用 3 条失败路径均指纹不变 |
| 安全 | 满足 | 4 类预算 fail-closed；放大走既有分类且拒绝时不发半帧；flags 保留位必须为 0；varint 拒绝非最小编码与第 11 字节（防无限循环） |

### 12.1 关键取舍

1. **偏向「按 tile 局部重同步」，牺牲「整场景一致性快照」**：漂移的 tile 单独重拉，
   代价从「一个 cell」降到「一块 tile」；代价是不存在「某一 tick 的全场景原子视图」，
   需要快照的下游必须自己协调。
2. **偏向「幂等重复」，牺牲「重复即告警」**：重复投递不报错，链路重传不会变成断连；
   代价是「客户端反复收到同一帧」不会被当成异常信号，只能靠 `unchanged` 计数观察。
3. **偏向「比例作为发送方策略」，牺牲「接收端严格性」**：接收端接受任何放得下的增量，
   保证一定能收敛；代价是接收端无法用它做防御——防御责任落在发送端的 `plan_tick` 与
   放大账本上。
4. **偏向「定宽 tile 键 + i64 高度」，牺牲「最紧凑编码」**：每块 tile 固定多花几个字节，
   换来 O(1) 定位、可预测的最坏长度、以及不会静默截断的高度值。
