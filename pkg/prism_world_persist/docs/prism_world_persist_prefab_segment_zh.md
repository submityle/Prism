# 预制体覆盖（prefab override）段持久化设计

本文档说明 `prism_world_persist` 如何把场景实例上的覆盖集（字段覆盖 + 结构性覆盖）随 checkpoint
一起落盘，以及为什么格式和校验规则是这样。相关实现：`src/prefab.rs`（数据模型 / 预算 / 错误）、
`src/prefab_codec.rs`（`PWF1` 帧编解码）、`src/checkpoint.rs`（世代组装与回退分类）、
`src/physics_codec.rs`（帧切分）、`src/integrity.rs`（巡检）。

## 1. 目标与非目标

### 目标

1. **重启后逐字节恢复**：哪些实例上盖了哪些字段、盖的值是什么、以及结构性改动（加实体 / 删实体 /
   加组件 / 删组件），必须与写入时完全一致，包括顺序。
2. **身份稳定**：覆盖条目的身份是 ECS 实体位（`generation << 32 | index`）加模板内局部实例 id，
   **不是**数组下标；场景映射变化时覆盖不会因为下标移动而改贴到别的实例上。
3. **版本化 + 硬拒绝**：来自更新版本的段必须被拒绝（不回退、不覆盖写）。
4. **三方一致性**：快照 `sequence` == 场景段 `sequence` == 覆盖段 `sequence`；覆盖引用的每个实例
   必须在场景映射集合内，否则显式报错（绝不静默跳过条目）。
5. **fail-closed 预算**：体数 / 字节 / 校验 work 三个维度，超限即在写目录之前拒绝。
6. 复用既有 `FormatTag` 版本门与 `CheckpointFallback` 回退体系，不引入第二套错误语义。

### 非目标

- 不做字段级增量帧：覆盖集是"作者意图"的一致性快照，字段级 delta 收益低于它的校验风险
  （见 §9 取舍）。
- 不持久化 `prism_scene` 运行时的中间结构（层级缓存、空间索引、脏标记）；这些由场景侧重建。
- 不改变 `prism_scene::Overrides` 的语义，也不依赖它（依赖方向是 `prism_world` →
  `prism_world_persist`，反向依赖会成环）。

## 2. 为什么在持久化 crate 里镜像一份类型

`prism_world_persist` 的 `Cargo.toml` **没有任何依赖**，`prism_scene` 也不依赖它。若直接复用
`prism_scene::overrides::OverrideSet`，就必须让本 crate 依赖场景 crate，而场景 crate 又要依赖本
crate 的序列化类型，依赖图成环。

因此本 crate 自带一组镜像类型（`PrefabValue` / `PrefabFieldPath` / `PrefabPropertyOverride` /
`PrefabStructuralOp` / `PrefabOverrideEntry` / `PrefabOverrideSet`），它们在**磁盘格式上是权威**，
向上层由 `prism_world` 负责与场景类型互转。镜像带来两个好处：

- 解码器可以拒绝"磁盘上有、内存里不合法"的输入（例如非规范路径、非稠密保留 id），而不是先构造出
  一个非法内存值再依赖调用方去校验。
- `prism_scene` 不需要为持久化新增任何公开 API（本次改动对 `prism_scene` **零修改**）。

代价是两套类型的转换代码（在 `prism_world`，不在本 crate），以及镜像值类型必须和场景侧的
`OverrideValue` 保持同构（`Bool / I64 / U64 / F32 / F64 / Str / Bytes`）。

## 3. 帧布局

覆盖段是同一个 generation 文件里的一个独立帧，形状与快照 / 场景 / 物理帧一致：

```text
PWF1 | format_version:u16le | payload_len:u32le | payload | crc32(payload):u32le
```

| 字段 | 宽度 | 说明 |
| --- | --- | --- |
| `magic` | 4 B | `PWF1`（`PREFAB_MAGIC`），与 `PWS1`/`PWS2`/`PWH1` 同风格 |
| `format_version` | 2 B LE | `FormatTag::Prefab.current().raw()`，当前 = 1 |
| `payload_len` | 4 B LE | payload 字节数，不含帧头与 trailer |
| `payload` | `payload_len` B | 见 §4 |
| `crc32` | 4 B LE | 只覆盖 payload，与其它段一致 |

帧固定开销 10 B（头）+ 4 B（trailer）。空覆盖段 = 10 + 12 + 4 = **26 B**。

generation 文件布局：

```text
PWP1 快照帧 ‖ [PWS2 场景帧] ‖ [PWH1 物理帧] ‖ [PWF1 覆盖帧]
```

覆盖帧放在最后，因为它是唯一"校验依赖别的段"的帧：实例身份要拿场景段的实体映射来证明，所以
只有场景段在场时它才有意义（缺场景段 ⇒ `PrefabSegmentError::SceneRequired`）。

## 4. payload 布局

```text
sequence:u64 | instance_count:u32
instance_count × {
    entity:u64 | local:u64 | property_count:u32 | op_count:u32
    property_count × { target:u32 | component:u64 | path | value }
    op_count       × { tag:u8 | ... }
}
```

每实例固定部分 24 B（`ENTRY_HEADER_LEN` = 8 + 8 + 4 + 4）。

路径 `path` = `segment_count:u32` + 每段 `tag:u8` + 内容：

| 段 tag | 名称 | 内容 |
| --- | --- | --- |
| 0 | `SEGMENT_NAME` | `len:u32` + UTF-8 字节 |
| 1 | `SEGMENT_INDEX` | `index:u32` |

路径用段序列而不是点号文本，避免"名字恰好是数字"与下标混淆：解码出的路径与编码前**完全同一**，
文本形式只作为 `to_canonical_string()` 的输出。

值 `value` = `tag:u8` + 载荷：

| 值 tag | 变体 | 载荷 |
| --- | --- | --- |
| 1 | `Bool` | `u8`（0/1） |
| 2 | `I64` | `i64` LE |
| 3 | `U64` | `u64` LE |
| 4 | `F32` | `u32` LE（`to_bits`） |
| 5 | `F64` | `u64` LE（`to_bits`） |
| 6 | `Str` | `len:u32` + UTF-8 |
| 7 | `Bytes` | `len:u32` + 原始字节 |

浮点按位模式存储，所以 `NaN` 的位模式也能原样回来；`PartialEq` 同样按位比较，`Eq` 因此成立。

结构性 op：

| op tag | 变体 | 布局 |
| --- | --- | --- |
| 1 | `AddEntity` | `local:u32 | parent:u32 | archetype_len:u32 | archetype×u64 | data_len:u32 | data` |
| 2 | `RemoveEntity` | `local:u32` |
| 3 | `AddComponent` | `target:u32 | component:u64 | data_len:u32 | data` |
| 4 | `RemoveComponent` | `target:u32 | component:u64` |

### 顺序是格式的一部分

实例按实体严格升序，实例内字段覆盖按 `(target, component, path)` 升序。解码器用
`PrefabOverrideSet::from_canonical` / `PrefabOverrideEntry::from_canonical` 重建，**任何其它顺序
直接拒绝**（`NotCanonical`），不做重排。这样"在原文件里对调两条记录"会失败，而不是悄悄把覆盖
挂到另一个实例上；同时保证"同一集合两次编码字节相同"。

## 5. 版本门与回退分类

版本判定发生在**读取 payload 之前**：magic → `format_version` → `payload_len` → payload → CRC。
测试 `a_newer_version_is_rejected_before_the_payload_is_read` 把版本改成 2 的同时破坏 payload，
仍然得到 `UnsupportedVersion`（而不是校验和不符），这就是"版本在解 payload 之前"的证据。

`unsupported_prefab_version(layout, found)` 用 `found > layout ? FromNewer : TooOld` 给出
`VersionRejection`，与场景段 / 物理段同一套 `UnsupportedVersion`。在 `checkpoint.rs` 里：

| 失败 | 分类 | 结果 |
| --- | --- | --- |
| `UnsupportedVersion` / `Codec(UnsupportedVersion)` | `GenerationParse::Fatal` | `CheckpointError::Format(FormatError::Unsupported)`，**硬拒绝，不回退** |
| `SequenceMismatch` | `Fallback(PrefabSequenceMismatch)` | 回退上一完整代 |
| `Codec(_)` | `Fallback(InvalidEncoding)` | 回退上一完整代 |
| `Scene(e)` | `classify_scene_failure(e)` | 沿用场景段分类 |
| 其它（截断 / CRC / 非规范 / 预算 / 身份 / 缺场景） | `Fallback(InvalidPrefabSegment)` | 回退上一完整代 |

硬拒绝的理由与其它段一致：文件是完整的、只是更新，静默回退会让旧 build 用自己的理解覆盖新 build
已经提交的覆盖数据。而 `save` 不会覆盖更新版本的世代：加载阶段就硬失败了，写入路径根本走不到。

同一个分类函数也用于增量路径（`reconstruct_delta`）与巡检（`integrity.rs` 的 `prefab_fallback`），
所以"损坏"在两个入口得到同一个结论，不会出现"加载器认为坏、巡检认为好"。

## 6. 身份与三方一致性

三方一致性集中在 `PrefabOverrideSet::validate_against_scene`：

1. `self.sequence != scene.sequence()` ⇒ `SequenceMismatch { prefab, checkpoint }`；
2. `entry_count > scene.binding_count()` ⇒ `InstanceCountExceeded { instances, bindings }`（快速拒绝，
   避免为大档案做逐条查找）；
3. 逐条：`scene_local(scene, entity)` 找不到 ⇒ `UnmappedInstance { entity }`；
4. 找到但 `local != entry.local` ⇒ `InstanceLocalMismatch { entity, stored, scene }`。

第 3、4 步都是**显式错误**，没有"跳过这条"的分支。`scene_local` 遍历所有树的 `bindings` 做二分查找：
绑定是按树存的，而覆盖条目指向的是实例，不是树。

构造期还有一层自成体系的结构校验（`validate_structural` + `assemble`）：

- 实体必须是可打包句柄（`entity != 0 && entity >> 32 != 0`），否则 `InvalidEntity`；
- 实例既无字段覆盖又无结构性 op ⇒ `EmptyInstance`（避免落一个空条目占位）；
- 字段覆盖的 `target` 必须是"基础 local"或该条目已添加的实体之一，否则 `ForeignTarget`；
- 结构性添加的 local 必须从 `RESERVED_LOCAL_BASE`（`0x8000_0000`）起**稠密**，否则
  `ReservedNotDense { expected, found }`；
- 父实体必须活着（基础 local 或已添加且未被删除），否则 `StructuralParentMissing`；
- 删除 / 加组件 / 删组件的目标必须活着，否则 `StructuralTargetMissing`；
- 重复删除 ⇒ `DuplicateRemoveEntity`；重复加/删同一组件 ⇒ `DuplicateAddComponent` /
  `DuplicateRemoveComponent`；`component == 0` ⇒ `InvalidComponent`；
- 字段路径必须非空且可规范化（名字非空、不含 `.`、不全是数字），否则 `EmptyFieldPath` /
  `NotCanonicalPath`。

这些规则与 `prism_scene::overrides` 的 `validate_for_plan` 同源同向，但**在本 crate 内独立实现**，
所以磁盘上的非法数据在解码阶段就被挡住，不需要先把一个非法值交给场景侧去发现。

## 7. 预算 fail-closed

`PrefabSegmentBudget { max_instances, max_bytes, max_check_work }`：

| 维度 | 默认上限 | 常量 |
| --- | --- | --- |
| 实例数 | 262 144 | `MAX_PREFAB_INSTANCES` |
| 段字节 | 4 MiB | `MAX_PREFAB_SEGMENT_BYTES` |
| 校验 work | 8 000 000 | `MAX_PREFAB_CHECK_WORK` |

work 的计费（`PrefabOverrideSet::work()`）：

```text
work = Σ_instance ( PREFAB_WORK_PER_INSTANCE(2)
                  + properties × PREFAB_WORK_PER_PROPERTY(3)
                  + structural  × PREFAB_WORK_PER_STRUCTURAL(4) )
```

每个维度都是"**等于接受、多一即拒**"（`>` 比较）。编码路径：`check_snapshot`（实例数 + work）→
组装 payload → `check_frame_bytes`（帧长）→ 返回。解码路径：`check_frame_bytes`（先按声明长度）→
解 payload 时 `check_instances`，每解完一个实例累加 `check_work`。**预算检查在分配之前**，
所以伪造的大 `count` 不会变成大分配。

"目录零写入"的保证来自调用顺序，而不是靠回滚：`CheckpointStore::commit` 先把整个 generation 编码
出来（`encode_generation` / `incremental_plan`，所有校验都在里面），成功后才
`create_dir_all` → `prune_keep` → 写 manifest → 写 generation。测试用"父目录不存在"的 base path
证明被拒的保存没有创建任何目录。

## 8. 字节级回退证据

两类穷举由测试直接驱动：

- **截断**：`for length in 0..frame.len()` 逐个前缀解码，**全部**必须 `Err`；另外追加 4 个尾随字节
  必须是 `TrailingBytes`（长度与内容不一致，不能当"更长帧"读过去）。
- **翻位**：对每个字节的每个 bit（`len × 8` 次）翻转后解码，结果只有两种允许形态 —— `Err`，或
  `Ok` 且内容与原始集合**完全相同**；测试断言"没有一次 `Ok` 但内容不同"，并且断言 `Err` 次数
  等于总次数（10 B 头 + payload + 4 B CRC 的结构下，任意单 bit 翻转都至少破坏 magic / 版本 /
  长度 / CRC 之一）。

世代级证据（`text/unit/prefab_tests.rs` 的 fallback 用例）：先写两代，再把最新一代的覆盖帧里
一个 payload 字节翻位，**并把 manifest 的整文件 CRC 同步重算**（否则 `ChecksumMismatch` 会在解析
段之前先命中，测不到段级分类）。之后 `load()` 必须回退到第 1 代，`rollback().reason()` 必须是
`CheckpointFallback::InvalidPrefabSegment`，且恢复出的覆盖集必须等于第 1 代写入的那一份。

## 9. 八维评估与取舍

| 维度 | 结论 | 依据 |
| --- | --- | --- |
| 性能 | 编码/解码 `O(条目数 × log 实例数)`（`from_canonical` 只做相邻比较，`validate_against_scene` 每实例一次二分查找）；空段 26 B，单实例固定 24 B + 内容 | 覆盖集通常远小于场景段；没有引入新的中间结构 |
| 效果 | 逐字节往返、顺序敏感、身份交叉校验，重启后"哪些实例上盖了什么"完全一致 | `store_round_trips_overrides_through_a_restart` 额外比对文件内该帧与独立编码逐字节相等 |
| 易用 | 上层只需 `save_complete_with_prefab` / `checkpoint_complete_with_prefab` / `restore_prefab` / `prefab()`；老 API 语义不变 | `save`/`save_with_scene`/`save_complete` 行为与之前逐字节相同 |
| 易维护 | 与场景段/物理段同构：同一套 magic+version+len+CRC、同一套 `FormatTag` 版本门、同一套 fallback 分类 | 三段代码几乎可以并排读；`classify_prefab_failure` 与 `classify_physics_failure` 一一对应 |
| 易拓展 | 加值种类只需新增 `tag` + 编解码分支；加 op 同理 | 段布局自描述（tag 驱动），不依赖固定宽度的联合体 |
| 易迭代 | 帧内嵌版本，升版走 `MigrationStep`（见 §10） | 版本门在 payload 之前，旧档仍可读 |
| 健壮 | 截断/翻位穷举零"成功但不同"；身份错配显式拒绝；预算 fail-closed 且目录零写入 | §7、§8 |
| 安全 | 所有宽度转换 `try_from` + `checked_*`；**生产代码零 `unwrap/expect/panic!/todo!/println!/unsafe`**；解码先验版本与长度再分配 | `cargo clippy -D warnings` 干净；`#![forbid(unsafe_code)]` |

### 关键取舍

- **整段重写 vs 字段级 delta**：选整段。理由：覆盖集是作者意图的整体，字段级增量会让"删掉一个覆盖"
  与"从没写过"在磁盘上难以区分，而且每条 delta 都要再带一份身份与路径，压缩比接近 1。
- **顺序拒绝 vs 解码时排序**：选拒绝。理由：排序会把"文件被改动过"变成"内容被悄悄修好"，违反
  "零『解码成功但内容不同』"。
- **镜像类型 vs 依赖场景 crate**：选镜像。理由：避免循环依赖，且解码期就能拒绝非法值。
- **覆盖段要求场景段**：选强制。理由：没有场景映射就无法证明身份，宁可 `SceneRequired` 也不落一个
  无法验证的覆盖集。
- **巡检用默认预算**：`IntegrityScanner` 没有调用方预算可传，用 `PrefabSegmentBudget::DEFAULT`
  校验覆盖段，避免"加载器能读、巡检报损坏"的假阳性。

## 10. 版本演进与迁移

`FormatTag::Prefab` 当前只有 v1（`PREFAB_FIRST_VERSION = PREFAB_VERSION = 1`），与物理段一样是
"新家族的第一个 ABI"，**没有迁移边**：`ArchiveVersions::version_of(FormatTag::Prefab)` 返回 `None`，
`migration.rs` 的三处 `match` 把它归到 `Physics` 同一臂。迁移（`migrate_with`）会把覆盖段**原样重新
编码**，不会因为"重写一次"而丢掉作者的覆盖。

如果将来把段升到 v2：

1. `FormatTag::Prefab::current()` 改为 2、`min_readable()` 保持 1（可在读范围含 v1）；
2. 在 `MigrationRegistry::with_standard_steps` 注册 `PrefabV1ToV2`（`tag()` 返回
   `FormatTag::Prefab`，`from()` = 1，`to()` = 2），并在 `migration.rs` 的 `execute`/`validate`
   分派里加 `FormatTag::Prefab` 分支；
3. `ArchiveVersions` 增加 `prefab: Option<FormatVersion>` 字段与 `new_complete(...)`（保持
   `new(snapshot, scene)` 不变），`check_readable` / `plan_to` 的 tag 列表加 `FormatTag::Prefab`；
4. 补一项不变量测试：v1 档经迁移后 `version_of(Prefab) == 2`，且覆盖集内容逐字段不变、`sequence`
   不变、`validate_against_scene` 仍通过。

## 11. 未完成边界

- `prism_world` 侧的"场景 `OverrideSet` ↔ 本 crate 镜像类型"转换不在本切片内（本 crate 不依赖
  场景 crate），目前由调用方按 §4 的语义自行映射。
- 不持久化 `prism_scene` 的 `OverridePlan` / `ComponentLayout` 指纹：覆盖集的合法性只依赖场景段的
  实体映射，不依赖布局指纹。若将来需要"布局变了要拒绝旧覆盖"，应新增一个布局指纹字段并升版到 v2
  （走 §10 的迁移路径）。
- `validate_against_scene` 只证明"覆盖里的实例都能映射"，不证明"场景里每个实例都在覆盖集里"。
  后者是正常状态（大部分实例没有覆盖），因此不做双向校验。
- 跨平台掉电语义未验证：断电只保证"manifest 与 generation 要么都在、要么回退上一代"，这一点沿用
  既有多代 checkpoint 的原子写，本段没有额外的耐久性假设。
