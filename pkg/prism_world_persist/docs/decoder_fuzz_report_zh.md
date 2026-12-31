# 三个二进制解码器的确定性变异测试报告

本文件记录 `prism_scene`、`prism_asset_container`、`prism_world_persist` 三个
crate 的公开解码入口在**变异输入**下的行为，以及本轮补入的 property-based
（确定性）fuzz 测试。测试不修改任何 `src/**`；发现的问题只报告、不修复。

## 1. 方法与契约

每个 crate 一份独立测试文件，放在各自的 `text/integration/` 下，通过
`Cargo.toml` 的 `[[test]]` 注册：

| crate | 测试文件 | 需要的 feature |
| --- | --- | --- |
| `prism_scene` | `text/integration/decoder_fuzz.rs` | `std` |
| `prism_asset_container` | `text/integration/decoder_fuzz.rs` | 无（默认构建即运行） |
| `prism_world_persist` | `text/integration/decoder_fuzz.rs` | `std` |

**语料来源**：全部来自各 crate 的公开编码器（`encode_template`、
`ContainerWriter::finish`、`block::encode_with_block_size`、
`RuntimePatchDescriptor::encode`、`encode_delta`、`encode_log`、
`encode_snapshot`、`encode_scene_frame`、`encode_physics_frame`、真实的
`EditJournal` / `SegmentedJournal` 段文件）。因此每条变异体都是“发布版本真实
写得出”的字节的扰动，而不是虚构的格式。

**生成器**：自写的 SplitMix64，固定种子（`0x5EED_0A11_C0DE_0001` 与
`…0002`），不引入 `rand`/`proptest` 依赖。所有抽样步长由语料长度决定，失败可
从二进制本身复现。

**变异算子**：

- 单 bit 翻转（小语料**逐位穷举**，大语料按 `len*8/预算` 步长抽样）；
- **每一个**严格前缀截断（`0..len`，逐字节长度边界）；
- 长度字段篡改：`±1`、`0`、`u32::MAX`（必要时重算校验和，让结构检查而不是
  校验和先短路）；
- 计数/偏移/标识字段篡改（条目数、块数、chunk 索引、guid、对齐、`codec`）；
- 整段 `0xFF`/`0x00` 覆盖、随机位置随机字节替换（512 条/语料）；
- 磁盘段文件：抽样 bit 翻转、8 档截断、尾部追加垃圾。

**断言契约**（三个 crate 统一）：

1. **不 panic**：任何变异体都不得触发 panic / abort（测试不 `catch_unwind`，
   一旦 panic 即测试失败）。
2. **接受即规范**：解码返回 `Ok` 时，重编码必须与输入逐字节相同（
   `PWP1` 载荷体按有序映射写出、容器目录按 guid 升序、PAP1 是规范编码），
   即“接受”不允许存在编码器会静默改写的自由度。
3. **错误必须落在公有错误类型上**：借助 `matches!` / `let Ok(..) = .. else`
   断言错误枚举变体，不使用 `unwrap()`/`expect()`（与生产代码同一禁令）。
4. **旧版本帧语义等价**：`PWS1` 与 v1 `PWP1` snapshot 帧由当前帧的头部改写而
   成，必须解码成**同一个值**，从而把“版本迁移只是头部差异”钉成断言。
5. **磁盘段文件**：要么恢复出一致状态（段索引递增、`records <= end_sequence`），
   要么返回 crate 的错误类型且错误串非空；恢复过程不得 panic。

## 2. 用例规模

| crate | 测试数 | 变异用例数 | debug 耗时（热） |
| --- | --- | --- | --- |
| `prism_scene` | 14 | 4644 | 0.57s |
| `prism_asset_container` | 8 | 11069 | 0.07s |
| `prism_world_persist` | 7 | 6207 | 0.66s |

精确计数已 pin 在测试里（`assert_eq!(cases, N, …)`），数字变动会直接让测试
失败：

| 测试 | 用例数 |
| --- | --- |
| `prism_scene`：plan 逐位翻转 / template 逐位翻转 | 1056 / 1992 |
| `prism_scene`：plan 前缀截断 / template 前缀截断 | 132 / 249 |
| `prism_scene`：plan 长度字段 / plan 语义引用 / template 长度字段 | 86 / 52 / 47 |
| `prism_scene`：field-slot `byte_offset` / 随机替换 ×2 轮 | 6 / 512 + 512 |
| `prism_asset_container`：容器逐位抽样 / 容器前缀截断 | 2484 / 621 |
| `prism_asset_container`：header+record 篡改 / 语义篡改 | 113 / 4 |
| `prism_asset_container`：PAP1 篡改 / block 索引篡改 / 随机替换 | 2329 / 5006 / 512 |
| `prism_world_persist`：PWP1 小帧（delta、transaction） | 1530 |
| `prism_world_persist`：PWP1 大帧（log、snapshot、v1 snapshot） | 2529 |
| `prism_world_persist`：PWP1 header/count / PWS 帧 / PWH1 帧 | 15 / 1125 / 894 |
| `prism_world_persist`：PWJE 段文件 / PWJS 段文件 | 57 / 57 |

合计 **21920** 条变异用例，另有若干手写的“非规范但合法”控制用例（例如容器
对齐放宽、PAP1 revision 合法区间）用于证明扫描没有“拒绝一切”而假通过。

## 3. 观察到的行为

### 3.1 防御正常的部分

- 三个 crate 的所有解码入口在 21920 条变异体下**没有一次 panic**，也没有出现
  越界读、整数溢出回绕导致的静默接受。
- 严格前缀截断（共 621 + 132 + 249 + 若干大帧边界）**全部被拒**，没有出现
  “半成品返回”：`prism_asset_container` 的前缀截断在 `ContainerReader::new`
  阶段即因 `total_len != source_len` 被拒（`InvalidHeader`），`PWP1`/`PWS`/`PWH1`
  帧则因 `payload_len` 与实到字节不符而被拒。
- 重算校验和之后的结构性篡改（条目数、body 计数、块数、偏移）仍然被拒，
  说明长度/计数/边界检查是独立的第二道防线，而不是全靠 CRC。
- 重新 seal 的语义篡改（重复 guid、目录逆序、记录越界、对齐非法）分别落到
  `DuplicateGuid` / `InvalidDirectory` / `OutOfBounds` / `InvalidAlignment`，
  错误分类是准确的。
- `PWS1` 与 v1 `PWP1` snapshot 帧解码结果与当前版本一致，且能重编码为当前
  格式（`PWS1` 报告版本号为 `1`），迁移等价性成立。
- 两个磁盘 journal 的段文件在 bit 翻转/截断/追加垃圾下均未 panic；被接受的
  情况都由“截断最后一帧”恢复路径消化，段索引保持递增。

### 3.2 发现的问题（仅报告，未修改 `src/**`）

1. **`pkg/prism_asset_container/src/patch.rs:178,193,215,220-226` 生产代码使用
   `.unwrap()`**（共 10 处）。虽然这些 `try_into` 的切片长度由前置的长度检查
   保证，但 CODE_RULES §7.4 要求库不 panic；`decode` 是公开入口，建议改为
   `let Ok(..) = .. else { return Err(PatchDescriptorError::InvalidFormat) }`。
2. **`pkg/prism_asset_container/src/patch.rs:234` 存在内联
   `#[cfg(test)] mod tests`**，违反 CODE_RULES §8.3“测试收口到 `text/`、
   `src/**` 不放 `#[cfg(test)]`”。本轮按要求未移动该模块。
3. **`pkg/prism_scene`：`FieldSlot::byte_offset` 在解码期不校验上界**，
   由 `pkg/prism_scene/src/materialize.rs:409-420` 的
   `MaterializeError::FieldSlotBounds` 兜底。这是分层设计（解码只保证线格式，
   物化期保证语义），但意味着“解码成功”不等于“可安全物化”，文档应收口。
4. **`pkg/prism_scene`：`SceneTemplate.schema` 接受任意 `u32`**（例如
   `1 -> 2` 会被接受并原样回写）。若 schema 取值域有约定，解码期应有
   `InvalidValue` 检查。
5. **`prism_world_persist` 的 `WorldState` 没有公开构造/写入接口**，因此
   snapshot 语料只能是空状态；snapshot 的**对象记录分支**未被本轮变异直接覆盖
   （该分支与 `decode_delta` 共享 `OverrideValue` 值编码，delta 语料已覆盖值
   路径）。如需更强覆盖，需要新增公开的 `WorldState` 写入入口，属 `src/**`
   变更，超出本轮写集。

`prism_asset_container::ContainerError::Source(String)` 是唯一携带 `String` 的
变体，只由 `RangeSource` 的 I/O 失败包装（`block.rs:873,917,996`、
`reader.rs:464,1749`、`mmap_view.rs:341`）；纯内存解析路径不可达，因此
“内存变异不得产生 `Source`”可以作为断言成立。

## 4. 三 crate 全量测试对照

测试在改动前后各跑一次（`--offline`，debug profile）：

| crate | 命令 | 改动前 | 改动后 |
| --- | --- | --- | --- |
| `prism_scene` | `cargo test -p prism_scene --offline` | 421 passed, 1 ignored | 435 passed, 1 ignored |
| `prism_asset_container` | `cargo test -p prism_asset_container --features mmap --offline` | 201 passed | 209 passed |
| `prism_world_persist` | `cargo test -p prism_world_persist --features std --offline` | 182 passed | 189 passed |

增量恰好等于新增测试数（14 / 8 / 7），没有改变任何既有用例的通过状态。`prism_asset_container`
的 fuzz 目标没有 feature 门控，默认构建（不带 `mmap`，该配置下既有用例总数为 152）里同样会
运行并全绿。

## 5. 复现

```bash
cargo test -p prism_scene --offline --test decoder_fuzz
cargo test -p prism_asset_container --offline --test decoder_fuzz
cargo test -p prism_world_persist --features std --offline --test decoder_fuzz
```

三个测试文件都只用固定种子与固定语料，重复运行结果逐字节一致；磁盘段测试在
系统临时目录下建独立目录并在结束时删除，不会在仓库内留下文件。
