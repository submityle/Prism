# prism_world_network 复制增量体确定性压缩（wire compaction）

- 范围：`pkg/prism_world_network` 的 `delta_codec`（新增）+ `residency_delta` / `scene_tree_delta` /
  `delta_common` 的接线；不触碰任何 `Cargo.toml`、不引入第三方依赖
- 对应实现：`src/delta_codec.rs`、`src/delta_common.rs`、`src/residency_delta.rs`、
  `src/scene_tree_delta.rs`、`src/bandwidth.rs`、`src/lib.rs`
- 可执行证据：`text/unit/delta_codec_tests.rs`（22 个）、
  `text/unit/bandwidth_compression_tests.rs`（8 个）、既有 `text/unit/{residency,scene_tree}_delta_tests.rs`
  与 `text/unit/aoi_bandwidth_tests.rs`（187 个基线，全部保持绿）

## 1. 问题与目标

两条复制协议的增量体在 v1 是「逐条绝对值平铺」：`bandwidth.rs` 的能量账本已经能给每个 op 定价、
`select()` 已经能在 `max_tick_bytes` 内贪心填充，但**体本身没有压缩**。实例多、组件多的场景下
单帧 body 到几十 KB，而其中大量字节是结构性冗余：

| 冗余来源 | v1 代价 |
| --- | --- |
| 每个整数固定宽度 | `u64` 字段恒 8 B，而典型值是 1~3 |
| 组件/override 长度 | 恒 4 B，典型 < 256 |
| 场景记录 tag 字节 | 每记录 1 B，但**段号已隐含记录类型** |
| 变体 present / persistent 双标志 | 恒 2 B，实际只有 4 种组合 |
| rebinding 的 entity 键 | 恒 8 B，而同一棵树内相邻 entity 只差几个 slot |

目标是在不改变任何语义、不改变账本口径、不破坏既有失败域的前提下，把上述冗余去掉。

## 2. 编码设计

### 2.1 位置：body 层的纯字节变换

压缩层**不是**协议的一部分，而是一个 `(schema, raw body) → compact body` 的纯函数：

```rust
pub fn compact_encode(schema: BodySchema, raw: &[u8]) -> Result<Vec<u8>, DeltaCodecError>;
pub fn compact_decode(
    schema: BodySchema,
    compact: &[u8],
    budget: &CodecBudget,
) -> Result<Vec<u8>, DeltaCodecError>;
```

- `raw` 永远是 v1 的**规范化平铺体**（`encode_body_v1` 的产物）。因此压缩层不需要知道
  「这条记录是新增还是移除」「这棵树注册过没有」，只需要知道字段宽度与顺序。
- 解压产出 raw，再交给**原有的**解析器（`decode_body_v1`）。所有语义校验、规范序校验、
  预算校验、错误枚举完全复用，压缩层不复制任何业务判断。
- 两个协议模块只做三件事：`encode_body()` = `compact_encode(schema, &self.encode_body_v1()?)`；
  `decode_body()` = `compact_decode(..)` 后交给 `decode_body_v1`；帧头版本字节选择走哪条路径。

这样切分的收益是可测的：**压缩层可以独立穷举损坏域**（见 §6），而协议层保持既有测试不变。

### 2.2 变长整数前缀码

所有整数（`u8` 之外）都走同一个前缀码，取 UTF-8 的长度前缀思路但把「lead 携带高位、后续字节按
小端携带低位」写死：

| class | 字节 | 载荷位 | lead 模式 | 值域 |
| --- | --- | --- | --- | --- |
| 1 | 1 | 7 | `0xxxxxxx` | `< 2^7` |
| 2 | 2 | 14 | `10xxxxxx` | `< 2^14` |
| 3 | 3 | 21 | `110xxxxx` | `< 2^21` |
| 4 | 4 | 28 | `1110xxxx` | `< 2^28` |
| 5 | 5 | 35 | `11110xxx` | `< 2^35` |
| 6 | 6 | 42 | `111110xx` | `< 2^42` |
| 7 | 7 | 49 | `1111110x` | `< 2^49` |
| 8 | 8 | 56 | `11111110` | `< 2^56` |
| escape | 1+W | 定宽 | `11111111` | `>= 2^56`，后接字段定宽小端 |

- `value = (lead & mask) << 8*(class-1) | Σ continuation[i] << 8*i`。
- `class` 由值**唯一**决定（取最小的 `c` 使 `value < 2^(7c)`），解码端重新算出 `class` 并要求与
  编码时一致，否则 `NonCanonicalInteger{offset}`——这是「同值同字节」的第一条硬约束。
- escape 的宽度由**字段的定宽**决定（`u64` 字段 8 B、`u128` 字段 16 B），因此 escape 是定长的，
  不存在歧义。为什么需要 escape：字节对齐的前缀码在 56 位之后无法再用 lead 表达更高位，
  如果强行继续加前缀，`u128` 模板 id 会出现 9 字节前缀头反而更贵。escape 让最坏情况是
  `width + 1` 字节，只有 `>= 2^56` 的值才会触发。
- 有符号值（sector 的 `x/y/z`）先 zigzag（`(v << 1) ^ (v >> 63)`，对 `i64` 是双射）再走同一套前缀码。

代价与边界（写进 §10）：一个恰好 `2^56` 的值要 9 B 而不是 8 B。这是**唯一**的体积回退，
且只发生在雪花 id / 极端坐标上；`the_worst_case_grows_by_at_most_one_byte_per_integer` 把这个上界
钉死为「每个整数字段至多 +1 字节」，实测病态体只涨 6 B。

### 2.3 记录编码

十二字节的 6×`u16` 段计数头**原样保留**。理由有三条：`DELTA_BODY_HEADER == 12` 因此对所有
既有账本不变量仍成立；解码端可以在读任何 payload 之前就用它做条目预算与上界；它是 `decode_body`
既有错误分类（`LengthOverflow` / 声明计数不匹配）的输入。

**residency**（`BodySchema::Residency`）：

| 记录 | v1 | v2 |
| --- | --- | --- |
| sector | `level(1) x(8) y(8) z(8)` = 25 B | `level(1) var(zigzag x) var(y) var(z)` = 4..28 B |
| tree | `template(16) id(8)` = 24 B | `var(template) var(id)` = 2..26 B |
| rebinding | `tree(24) count(2) n×(entity(8) local(8))` | `tree var+var, var(count), var(entity₀), var(entityᵢ−entityᵢ₋₁), var(localᵢ)` |
| variant | `tree(24) present(1) [flag(1) [id(16)]] tier(1) len(4) payload` | `tree var+var, control(1), [var(id)], tier(1), var(len), payload` |

**scene tree**（`BodySchema::SceneTree`）：段号已经隐含记录类型，所以 v2 **去掉 tag 字节**；
编码器仍读 v1 的 tag 并要求与段号一致，不一致是 `SectionTagMismatch{section, tag}`（既保留了
「显式 tag」这条设计不变量，又不为它在线上付字节）。

| 记录 | v2 布局（在 v1 基础上去掉 tag、长度变 varint） |
| --- | --- |
| TreeAdd / TreeRemove | `var(template) var(id)` |
| InstanceAdd | `var(tree) var(local) control(1) [var(persistent)] tier(1) var(len) payload` |
| InstanceRemove | `var(tree) var(local)` |
| ComponentUpdate | `var(tree) var(local) var(len) payload` |
| VariantUpdate | `var(tree) var(local) control(1) [var(persistent)] tier(1)` |

### 2.4 控制字节

把 v1 的 present / persistent 双标志折成一个字节，并且**未定义位必须为 0**：

| schema | bit0 | bit1 | bit2..7 |
| --- | --- | --- | --- |
| residency variant | present | persistent | 必须 0（否则 `ReservedControlBits`） |
| scene variant | persistent | — | 必须 0 |

`present == 0` 时只发 `0x00`，后面的 tier / payload 全部省略（v1 也要发 present+tier）。
`present == 0` 但 persistent 位为 1 是非法组合（`PersistentWithoutVariant`）——v1 里这个组合
不可表达，v2 里它可表达，所以必须显式拒。

### 2.5 rebinding 的 entity 递增

`EntityBinding.entity` 是打包的 `Entity::to_bits()`（低 32 位 slot、高 32 位 generation），
树内绑定严格升序。v2 在**单条记录内**发首项绝对值、后续发 `entity.wrapping_sub(prev)`
（`u64` 回绕，双射，所以任何升序序列都能无损往返）。作用域刻意限制在一条记录内：
如果跨记录共享前缀，单 op 成本就会依赖「同帧里还有哪些 op」，账本的可加性立刻失效（§8）。

### 2.6 为什么没有显式字段字典

任务书举的例子是「字段字典 + 差值/RLE + 位宽收缩」。实际落地的是**模式即字典**：

- 显式字典（帧内表）要在 body 里付 header 成本，且把「同一条 body 的字节」变成「依赖表」，
  解码就多了一个必须一致的状态，每次编码都要重新决定表项集合——这会破坏 §3 的「两遍逐位相同」
  与 §8 的「逐条可加」。
- 字段的语义完全由 schema 固定（6 个段、每段的字段顺序与宽度常量），所以「前缀码 + 控制字节」
  已经拿到了字典的全部收益（小值 1 字节、组合标志 1 字节），成本为 0。
- 差值只用在**唯一有序且密集**的字段（rebinding entity），其余字段的相邻差值分布没有增益，
  加了反而引入跨记录状态。

## 3. 确定性论证

「同一输入必产生同一字节流」在这里是四条可测命题：

1. **每个字段的编码由值唯一确定。** 前缀码的 class 是值的最小可行长度（编码端 `var_class`
   唯一选择，解码端重算并要求相等），zigzag 是双射，控制字节由 (present, persistent) 唯一决定。
2. **没有跨记录状态。** 编码器唯一的「上下文」是 rebinding 记录内的前一个 entity，其作用域是
   一条自包含记录（v1 里这条记录也携带全部 entity）。因此 `encode(records)` 的字节流等于
   `concat(encode(record_i))`，与记录顺序无关。
3. **没有历史窗口 / 没有字典 / 没有协商参数。** `compact_decode` 只依赖 `(schema, bytes, budget)`
   三元组，不读前一帧、不读发送端状态，因此任意时刻、任意副本、任意顺序解码同一字节流得到
   同一结果。
4. **规范化是双向强制的。** 解码完成后，`Decoder::verify` 把产出的 raw **重新编码**并要求
   与输入逐字节相等，否则 `NotCanonicalBody{offset}`。这使 `compact_decode` 成为 `compact_encode`
   的严格逆（单射），也因此「非最短整数」「多余控制位」「尾随字节」全都无法冒充合法体。

实测：`two_passes_produce_identical_bytes` 对两种 schema 各做三次编码 + 两次解码，全部逐字节相等。

## 4. 协议兼容与版本

新编码作为**显式版本**进入既有帧，而不是隐式约定：

- `RESIDENCY_PROTOCOL_VERSION` / `SCENE_TREE_PROTOCOL_VERSION` 从 1 升到 **2**；
  `RESIDENCY_LEGACY_PROTOCOL_VERSIONS` / `SCENE_TREE_LEGACY_PROTOCOL_VERSIONS` 为 `&[1]`。
- 版本字节就在既有的 38 字节分片头里（`bytes[4]`），没有新增字段、没有新增帧类型。
- `delta_common::Envelope::accepts(version)` 只接受 `{2}` 与 legacy `{1}`；`decode_frame` 用它
  做入口门，`encode_chunk` 用它拒绝编出未声明的版本。
- `SharedChunk.version` / `ChunkHeaderKey.version` 携带版本，同一消息的分片版本不一致会被
  `disagreement()` 判为 `ChunkHeaderMismatch{field: "protocol_version"}`。
- `BodyFormat::{Raw, Compact}` 由版本映射：`1 → Raw`、`2 → Compact`，其它 → `UnsupportedVersion`。
  重组器按 chunk 的 `format()` 选择 `decode_body_v1` 或 `decode_body`。

**旧路径保留**：v1 的平铺体既可作为「legacy 编码器」（`encode_body_v1`）也可作为「legacy 解码器」
（`decode_body_v1`）使用，且两者都被测试直接钉住字节数。因此本次是**向后可读的格式升级**，
不是破坏性 ABI 变更；但**新发送端不再产出 v1**（`BodyFormat::Compact` 是默认），
若需要回退，`with_format(BodyFormat::Raw)` 可显式构造 legacy 分片。

## 5. 体积实测

全部数字来自真实测试运行（`cargo test -p prism_world_network --offline`），
不是估算。

### 5.1 三档场景（`the_three_bandwidth_scales_measure_the_compaction_ratio`）

| 场景 | v1 body | v2 body | 压缩比 | 省下 |
| --- | --- | --- | --- | --- |
| 单实例改 1 组件 | 110 B | 54 B | **2.04×** | 56 B |
| 120 实例各改 1 组件 | 11 772 B | 5 052 B | **2.33×** | 6 720 B |
| 全量 512 实例 | 50 188 B | 22 284 B | **2.25×** | 27 904 B |

### 5.2 residency 档（`the_residency_scale_measures_its_own_ratio`）

8 sector 增 + 8 sector 删、32 树注册 + 32 树移除、16 条 rebinding × 4 绑定、16 条变体：

| v1 body | v2 body | 压缩比 |
| --- | --- | --- |
| 4 412 B | 816 B | **5.41×** |

residency 的收益远高于 scene tree，因为 binding 的 `entity/local` 键对是低熵的密集整数，
v1 每条 16 B，v2 通常 2~3 B。

### 5.3 场景协议既有三档（`text/unit/scene_tree_delta_tests.rs`）

| 用例 | v1 body | v2 body | 压缩比 |
| --- | --- | --- | --- |
| 小快照（2 树 3 实例） | 199 B | 96 B | 2.07× |
| 中快照（64 树 96 实例） | 2 031 B | 1 002 B | 2.03× |
| 边界快照（512 树 1024 实例） | 15 714 B | 7 896 B | 1.99× |
| 单实例改 1 组件（增量） | 83 B | 50 B | 1.66× |
| 同一状态的全量快照 | 9 807 B | 4 938 B | 1.99× |

单 op 的压缩比最低（1.66×），因为 12 B 的段计数头在大体里可摊薄、在小体里占比高——这是
「保留 12 B 头」这个决策的直接代价，也是它换来账本可加性的地方（§8）。

### 5.4 单记录

| 记录 | v1 | v2 |
| --- | --- | --- |
| 一个 sector（`sectors_are_priced_at_their_compacted_width`） | 37 B 体（12 头 + 25） | 16 B 体（12 头 + 4） |
| 最坏（所有整数走 escape） | `the_worst_case_grows_by_at_most_one_byte_per_integer`：病态 6 整数字段体只涨 6 B | — |

## 6. 损坏域与 fail-closed

压缩层引入的每一个「可表达但不合法」的字节组合都必须有专属错误，且**在分配之前**拒绝：

| 损坏 | 错误 | 穷举证据 |
| --- | --- | --- |
| 任意前缀截断 | `Truncated{offset, needed, available}` | `every_truncated_prefix_is_rejected`：两种 schema 的**每个** `len-1` 前缀全 Err |
| 段计数头翻位 | `Trailing/Truncated/NotCanonicalBody` | `every_bit_flip_in_the_count_header_is_rejected`：前 12 B × 8 bit = 96 次全 Err |
| 非最短整数 | `NonCanonicalInteger{offset}` | `a_non_minimal_integer_is_rejected`（class 2 写值 1） |
| 未定义控制位 | `ReservedControlBits{schema, bits}` | `a_reserved_control_bit_is_rejected`（`0x80` / `0x04`） |
| present=0 却带 persistent | `PersistentWithoutVariant` | `a_persistent_flag_without_a_variant_is_rejected` |
| 尾随字节 | `TrailingBytes{offset, remaining}` | `trailing_bytes_are_rejected` |
| 段 tag 与段号不符（编码侧） | `SectionTagMismatch{section, tag}` | `a_mismatched_section_tag_is_rejected_on_encode` |
| 长度越界 | `LengthOverflow` | 由 `checked_add` 保证（与既有 `raw` 路径同口径） |
| 输出溢出 `u64` 字段 | `IntegerOverflow{field, value}` | 防御性分支：字段定宽 escape 使该分支按构造不可达，保留是为了「未来放宽字段宽度时仍然 fail-closed」 |
| 分配失败 | `AllocationFailed` | `try_reserve_exact`，不用 `reserve` |

### 6.1 单 bit 翻位的完整口径

`every_single_bit_flip_is_never_silently_absorbed` 对两种 schema 的整个 compact 体做
`len × 8` 次单 bit 翻位，并断言**每一次**要么 `Err`，要么「解码出的 raw 与原文不同」：

- 结构性字段（前缀 lead、控制字节、长度、计数）翻位 → `Err`。
- 值字节（小整数的低位、sector 的 `level`、变体的 `tier`）翻位 → 可能仍是合法体，但产出的 raw
  必然不同。这与 v1 平铺体完全同构（v1 的 `u64` 低位翻位同样是合法体），**不是新引入的弱点**：
  体级校验从来不是校验和，帧级的 32 位 `body_checksum` 才是，而两个协议既有的
  `every_single_bit_flip_is_rejected`（整帧穷举，residency 218 B × 8、scene 帧 × 8）在本轮
  仍然全绿，证明压缩后 checksum 覆盖的仍然是线上真实字节。
- `a_flip_inside_an_opaque_payload_changes_the_carried_bytes` 单独证明 override payload 是**逐字节
  透传**的：翻一位就改一位，不会被重新解释。

### 6.2 为什么「fail-closed」是可证的

解码路径的顺序是：`budget.check()` → 字节预算 → 工作预算 → 读并验 12 B 头 → 条目预算 →
`try_reserve_exact` → 逐字段解码（每次取值都做范围与规范化检查）→ 尾随字节检查 → 重编码比对。
所有拒绝都发生在「写入 `out` 之前」或「`out` 只被丢弃」的位置；函数签名返回 `Result<Vec<u8>>`，
没有可变出参，因此**不存在「部分解码结果」这种东西**。

## 7. 预算（三维，分配前检查）

```rust
pub struct CodecBudget { max_work: usize, max_bytes: usize, max_entries: usize }
```

| 维度 | 计量 | 检查时机 | 上界推导 |
| --- | --- | --- | --- |
| `Bytes` | compact 体字节数 | 任何读之前 | 直接比较 `compact.len()` |
| `Entries` | 6 个段计数之和 | 读头之后、任何 `try_reserve` 之前 | 饱和加法，不会溢出 |
| `Work` | 每读 1 字节 1 单位 + 每记录 1 + 每 binding 1 + 重编码 1 字节 1 | 逐次累加，超限立即返回 | 每次 charge 都 `saturating_add` |

- **分配前检查**：输出缓冲的容量上界是 `12 + (len − 12) × 16`（每个字段至少占 1 个 compact 字节、
  至多占 16 个 raw 字节），完全由**已校验的输入长度**推导，不由计数推导。`try_reserve_exact`
  失败是 `AllocationFailed`。因此一个 4 B 的恶意计数头不能让解码器预分配 4 GiB。
- **差一即拒**：`a_body_that_exceeds_the_{byte,entry,work}_budget_is_rejected` 三个维度各减一，
  断言 `BudgetExceeded{dimension, limit, requested}` 的**三个字段都精确**（`requested` 恰好等于
  该维度的真实需求），并且「恰好等于需求」的预算能成功解码——这同时是 §7 的精确性证明。
- **`EmptyBudget`**：任一维度为 0 不是「无限制」而是错误，且在读第一个字节之前返回
  （`an_empty_budget_is_rejected_before_any_byte_is_read`）。
- **协议侧推导**：`ResidencyBudget::codec_budget()` 与 `SceneTreeBudget::codec_budget()` 把既有
  五/四维预算映射成三维，保证「协议预算通过 ⇒ 压缩层预算必通过」：
  - residency：`entries = 2·max_sectors + 2·max_trees + max_bindings + max_variants`，
    `bytes = max_message_bytes`，`work = 2·bytes + 2·entries`。
  - scene tree：`entries = 2·max_trees + max_instances`，`bytes = max_message_bytes`，
    `work = 2·bytes + 2·entries`。
  - 因为实际工作量是 `2·len + records + bindings ≤ 2·bytes + 2·entries`，推导值恒为实际值的上界，
    即压缩层永不成为「新的、更早的」失败点。

## 8. 与带宽账本一致

账本的口径是「一个 op 的成本 = 它在 body 里占的字节（不含 12 B 头）」，
`select()` 在 `max_tick_bytes` 内按成本贪心填充，`plan.bytes()` 等于
`FRAME_OVERHEAD + DELTA_BODY_HEADER + Σ cost`。压缩后这个口径**必须**仍然精确，否则预算就是错的。

实现方式是让成本**从真实编码器回读**：`scene_op_cost` / `residency_op_cost` 构造单 op 差分、
调 `encode_body()`、减 `DELTA_BODY_HEADER`。因为 `encode_body()` 现在是压缩编码，成本自动变成
压缩后字节数。但这只有在编码是**逐条可加**时才成立，于是补了四条断言
（`text/unit/bandwidth_compression_tests.rs`）：

| 断言 | 用例 |
| --- | --- |
| 单 op 成本 == 单 op 体的 `len − 12` | `a_scene_op_cost_is_the_bytes_it_adds`、`a_residency_op_cost_is_the_bytes_it_adds` |
| 多 op 体 == `12 + Σ 单 op 成本` | `scene_body_bytes_are_the_header_plus_the_summed_op_costs`、`residency_body_bytes_are_the_header_plus_the_summed_op_costs` |
| 成本与同帧其它 op 无关（正序/逆序求和相等） | `an_op_cost_does_not_depend_on_its_neighbours` |
| 帧长 == `FRAME_OVERHEAD + body.len()`，且 `MIN_TICK_BYTES == FRAME_OVERHEAD + DELTA_BODY_HEADER + 1` | `a_frame_is_the_body_plus_the_shared_overhead` |

这也是 §2.5「entity 差值只在单条记录内」的**唯一理由**：跨记录共享前缀会让第二条记录的成本
取决于第一条，账本立刻失真。

既有账本测试（`text/unit/aoi_bandwidth_tests.rs` 的 `plan.bytes()` 断言、
`budget_keeps_the_highest_priority_op` 的「装不下两个 op」断言、两个协议测试里的
`body.len() + CHUNK_FRAME_OVERHEAD` 帧长断言）在本轮**未改一行**仍然全绿，这是账本口径没漂的
最强证据。

## 9. 可执行证据

`text/unit/delta_codec_tests.rs`（22 个）：

| 类别 | 用例 |
| --- | --- |
| 逐字节往返 | `a_residency_body_round_trips_byte_exactly`、`a_scene_tree_body_round_trips_byte_exactly`、`an_empty_body_is_the_count_header_alone` |
| 体积 | `the_three_bandwidth_scales_measure_the_compaction_ratio`、`the_residency_scale_measures_its_own_ratio`、`the_escape_form_carries_wide_values`、`the_worst_case_grows_by_at_most_one_byte_per_integer` |
| 损坏 | `every_truncated_prefix_is_rejected`、`every_bit_flip_in_the_count_header_is_rejected`、`every_single_bit_flip_is_never_silently_absorbed`、`a_flip_inside_an_opaque_payload_changes_the_carried_bytes` |
| 拒绝 | `a_non_minimal_integer_is_rejected`、`a_reserved_control_bit_is_rejected`、`a_persistent_flag_without_a_variant_is_rejected`、`trailing_bytes_are_rejected`、`a_mismatched_section_tag_is_rejected_on_encode` |
| 预算 | `a_body_that_exceeds_the_byte_budget_is_rejected`、`a_body_that_exceeds_the_entry_budget_is_rejected`、`a_body_that_exceeds_the_work_budget_is_rejected`、`an_empty_budget_is_rejected_before_any_byte_is_read` |
| 确定性 | `two_passes_produce_identical_bytes`、`the_schema_names_are_stable` |

`text/unit/bandwidth_compression_tests.rs`（8 个）：见 §8 表格再加
`the_shared_overhead_matches_the_chunk_frame_overhead`（`FRAME_OVERHEAD == CHUNK_FRAME_OVERHEAD`、
`DELTA_BODY_HEADER == BODY_COUNTS_BYTES`）与 `sectors_are_priced_at_their_compacted_width`。

真实计数：`cargo test -p prism_world_network --offline` → **217 passed / 0 failed** + 1 doctest
（基线 187 + 新增 30），`cargo fmt -p prism_world_network -- --check` 退出 0，
`cargo clippy -p prism_world_network --offline --all-targets` 在**新增/改动的四个文件**
（`delta_codec.rs`、`delta_codec_tests.rs`、`bandwidth_compression_tests.rs` 及两个协议模块的接线）
零告警；crate 内剩余 10 条 clippy 告警全部在未触碰的 `server_mesh.rs`（既有问题）。

## 10. 未完成边界（PLANNED）

- **跨记录列式 delta（同段内 template/id 前缀共享）**：能再省 15~25%，但它让「第 i 条记录的成本」
  依赖前 i−1 条，直接破坏 §8 的可加性；要吃得下这个收益必须重写 `select()` 的定价模型（改为
  「按帧整体定价 + 单调性约束下的贪心」）。本轮不做。
- **位级打包**：把 `tier`（3 bit）、`level`、控制位塞进同一位流。收益 <1%（这些字段每条记录
  只占 1 B），却让「按字节翻位穷举」的损坏域变成「按位」并显著加长解码器。本轮不做。
- **熵编码（Huffman / FSE）**：无外部依赖前提下要自研解码表，且小体（<200 B）上
  表头成本吃掉收益。本轮不做；`bandwidth.rs` 的账本已能观测到收益上限。
- **显式帧内字典**：见 §2.6，收益为负（破坏 determinism 与可加性）。
- **发送端回退到 v1 的自动化开关**：目前只有 `with_format(BodyFormat::Raw)` 手动构造。
  真正的版本协商（对端能力探测 → 降级）属于会话层，本轮未做。
- **多帧分片的带宽曲线**：本轮的体积证据全部是单消息 body；512 实例全量在 128 B 分片下的
  RTT/丢包重传成本未测量（`missing()` 只暴露缺口，重传调度在 `session_driver` 之上）。
- **`IntegerOverflow` 分支按构造不可达**：没有测试能触发它（字段定宽 escape 限制了值域）。
  保留是为了未来放宽字段宽度时不至于静默回绕。

## 11. 决策记录

1. **压 body 而不是压帧**：帧头 38 B + trailer 4 B 是共享的、且 `bandwidth.rs` 已把它当常量；
   压 `ChunkFrameHeader` 会让 `FRAME_OVERHEAD` 变成一个依赖内容的量，账本无法再加。
2. **保留 12 B 计数头**：换来 `DELTA_BODY_HEADER` 不变、条目预算可先验、错误分类可复用；
   代价是小体压缩比只有 1.66×（§5.3）。
3. **版本升到 2 而不是加一个新 kind**：kind 空间是协议命名空间（5/6 已被 wire 层占用），
   版本字节本来就是「体格式」的正确位置，且 `Envelope` 已有版本门。
4. **保留 v1 解码路径**：`encode_body_v1` / `decode_body_v1` 让「字节数钉死」的既有测试一行不改
   仍然有效，也让线上混跑的老客户端可读。这比删掉旧路径（要重写 6 个测试文件）成本低且更安全。
5. **错在 `XError::Compression(DeltaCodecError)`**：包一层而不是把 15 个变体摊进两个协议错误
   枚举，既避免两个枚举各长 15 个变体，又让「压缩层拒绝」在诊断上与「协议拒绝」可区分。
6. **scene 去掉 tag 字节、residency 保留 level 字节**：tag 由段号**完全决定**（有 `SectionTagMismatch`
   兜底），level 不是（`u8` 全域合法），所以只去掉前者。

## 12. 多维质量评估

| 维度 | 现状 | 依据 |
| --- | --- | --- |
| 性能 | 部分满足 | 编码一次线性扫描 + 一次 `try_reserve_exact`（容量上界由输入长度推导）；解码零逐记录分配（单一输出 `Vec`）。**未做基准**：没有 criterion 目标，只有体积与工作量的算术证据（§7）。热路径无锁、无 panic。 |
| 效果 | 满足 | 三档场景 2.04× / 2.33× / 2.25×，residency 5.41×；往返逐字节相等；解码是编码的严格逆（重编码比对）。 |
| 易用性 | 满足 | 默认 `encode_body()` / `decode_body()` 即为压缩路径，调用方零改动；`CodecBudget` 三维各有 getter 与 `check()`；`BodySchema`/`BodyFormat` 有 `as_str` 供诊断；协议预算自动推导（`codec_budget()`），调用方不必手算。 |
| 易维护性 | 满足 | 压缩层与协议层零语义耦合（纯字节变换），两个协议模块各只增加 3 处接线；`no_std + alloc`（只用 `alloc::vec::Vec`、`core`）；注释写「为什么」（如 §2.5 为何限制差值作用域）。 |
| 易拓展性 | 部分满足 | 新增 schema 只需扩 `BodySchema` 分支与 `compact_{en,de}code` 的 match；版本门已支持 legacy 列表，将来可加 3。**不足**：`BodySchema` 的 match 是穷举的，新增 schema 会强制改四处（可接受，编译器会点名）。 |
| 易迭代性 | 满足 | v1 编码/解码路径保留（`*_v1`），可逐格式对比与回退；体积数字全部钉在测试里，格式一改就会红；本轮文档 + `version/v0.1.0.md` 追加段同步。 |
| 健壮性 | 满足 | 全 `Result`，无静默吞错；三维预算分配前检查、差一即拒；截断/翻位/非最短/越界/尾随穷举证据（§6）；两次编码逐位相同；`try_reserve` 不 panic。 |
| 安全 | 满足 | 无 `unsafe`（crate 级 `#![forbid(unsafe_code)]`）；不引入任何第三方依赖（`Cargo.toml` 未改）；输入长度先校验再分配，计数头不能放大分配；解码器不持有跨帧状态，无「历史窗口投毒」面。 |

### 12.1 取舍记录

1. **偏向「账本可加性」牺牲「最高的压缩比」。** 跨记录列式 delta 能再省 15~25%，但会让单 op
   成本依赖上下文，`select()` 的贪心定价必须重写。当前选择保住了一条已经验证过的定价模型，
   压缩比落在 2.0~2.3×（scene）与 5.4×（residency）。可接受，因为带宽的第一优先级是
   「预算不能说谎」。
2. **偏向「字节对齐」牺牲「最后 1 bit」。** 位级打包收益 <1%，却把损坏域从字节变成位、
   把解码器复杂度抬高一档。当前选择让「按字节翻位穷举」这类证据仍然成立。
3. **偏向「旧路径保留」牺牲「代码量」。** `encode_body_v1` / `decode_body_v1` 是纯冗余代码
   （约占两个协议模块各 80 行），但它们让 187 个既有测试一行不改地继续作为回归网，
   也让线上混跑可读。删掉要重写 6 个测试文件且丢掉「字节数被钉死」这层保护。
4. **偏向「escape 定宽」牺牲「最坏情况 +1 B/整数」。** 前缀码在 56 位后无法再表达更高位，
   选 escape 而不是继续加前缀（后者对 `u128` 更贵）。最坏情况被
   `the_worst_case_grows_by_at_most_one_byte_per_integer` 钉住。
5. **已知未覆盖项**：无性能基准（§12 性能维度）、无多帧分片的带宽曲线、无版本协商降级、
   `IntegerOverflow` 分支不可测。均记入 §10 PLANNED。
