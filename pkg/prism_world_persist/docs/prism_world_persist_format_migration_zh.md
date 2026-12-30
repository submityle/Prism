# 存档格式版本与迁移（PWP1 v2 / PWS2 v2）

目标：给世界持久化的磁盘格式一个**显式的、可演进的版本维度**，并给出"旧存档能上迁、新存档不降级、迁移失败零写入"的完整策略。本文档记录字节布局、版本语义、迁移链契约、写盘策略、预算与证据。

## 1. 为什么不能再靠魔数尾字节

v1 时代版本信息是隐式的：快照帧靠 `PWP1 | kind` 区分种类，场景段靠 `PWS1 | version:u8` 的 4 字节魔数里那个 `1`。这种写法有三个致命问题：

1. **没有"未知版本"的语义**：魔数改一位，旧读者只能报 `InvalidMagic`，无法区分"这是坏数据"还是"这是比你新的格式"。
2. **没有可读区间**：无法表达"我能读 v1 和 v2"。
3. **没有迁移入口**：读者对旧格式只有"拒绝"一种反应，于是格式演进等于"丢存档"。

因此 v2 给**两个 artifact 各自一个独立的 `format_version`**（不复用魔数尾字节，也不复用 `kind` 字节）：魔数只标识 artifact 家族，`version` 字段单独承担版本语义。

## 2. 磁盘格式

### 2.1 快照帧（`codec`）

```
v1: PWP1 | kind=4 | len:u32le | payload | crc32:u32le        header 13B
v2: PWP1 | kind=5 | version:u16le | len:u32le | payload | crc32:u32le   header 15B
```

- v2 用**新的 kind（5）**而不是给 kind=4 加字段：旧的 `kind=4` 帧仍然只有一个解释——「v1 快照，没有版本字段」。这是"旧存档有确定解释"的实现方式：不存在"v1 帧带版本字段"的可能，也就不需要猜。
- payload 与 v1 逐字节相同（`sequence:u64 | state`），`crc32` 仍只覆盖 payload，因此**升级版本不改 payload、不改 CRC**：唯一变化是 header 多两字节。
- 魔数保持 `PWP1`：`PWDF` 差量帧、事务帧、日志帧都与快照共享这个魔数，kind 才是种类判据。已有测试（`text/unit/snapshot_delta_tests.rs`）依赖"完整世代以 `PWP1` 开头、差量世代以 `PWDF` 开头"，改魔数只会破坏跨工件的不变量而不带来任何版本能力。

### 2.2 场景段（`scene_codec`）

```
v1: PWS1 | version:u8=1 | len:u32le | payload | crc32:u32le        header 9B
v2: PWS2 | version:u16le | len:u32le | payload | crc32:u32le       header 10B
```

- 场景段换了魔数（`PWS1` → `PWS2`），因为 `PWS1` 后面紧跟的 `version:u8` 是 v1 布局的一部分，位置与宽度都固定；只有换魔数才能干净地换掉 header 形状，且旧读者看到 `PWS2` 会报 `InvalidMagic`（而不是把新版数据误读成 v1 的 payload）。
- payload 与 v1 逐字节相同，`crc32` 仍只覆盖 payload。
- `PWS1` 的 `version` 字节只允许 1：写 2 会被判为"来自更新版本"（见 §3），而不是被当成 v1 数据读下去。
- 场景段仍**追加在同一个 generation 文件里、同一个 CRC 之下**（manifest 覆盖整文件），所以版本升级没有改变"同批提交"的原子性。

## 3. 版本语义：当前 / 可读 / 不可读（且不可读分两类）

每个 artifact 家族有一个 `VersionPolicy`：

| 概念 | 取值（当前） | API |
| --- | --- | --- |
| 当前版本（写） | v2 | `FormatTag::current()` |
| 可读区间 | `v1..=v2` | `VersionPolicy::readable()` → `VersionRange` |
| 不可读：太旧 | `v < v1` | `VersionVerdict::TooOld` |
| 不可读：来自更新版本 | `v > v2` | `VersionVerdict::FromNewer` |

`VersionPolicy::classify(found)` 是纯函数，返回值只有四种；`rejection(found)` 把两种不可读折叠成 `UnsupportedVersion { tag, found, supported, reason }`，`Display` 明确区分两句话：

- 太旧：`... is older than the oldest readable format version ...`
- 更新：`... was written by a newer Prism build and is not downgraded ...`

这条区分是硬要求：**来自更新版本的数据禁止静默降级**。因此 `format_version` 的判定发生在解码的**最早阶段**（读 header 之后、解 payload 之前），并且 `CheckpointStore::parse_generation` 把它映射为**硬错误**（`CheckpointError::Format`）而不是回退原因（`CheckpointFallback`）——回退到旧世代等于把"有人用新版写过数据"这个事实藏起来。

`FormatError::NotWritable { tag, requested, current }` 覆盖另一侧：调用方要求写一个本 build 不写的版本。

## 4. 迁移链

### 4.1 `MigrationStep`

```rust
pub trait MigrationStep {
    fn artifact(&self) -> FormatTag;
    fn source_version(&self) -> FormatVersion;
    fn target_version(&self) -> FormatVersion;
    fn migrate(&self, state: &ArchiveState) -> Result<ArchiveState, MigrationError>;
}
```

`migrate` 是**纯函数**：无 I/O、无全局状态、同一输入必然同一输出。标准步骤是 `SnapshotV1ToV2` 与 `SceneV1ToV2`（v1→v2 只改 header，payload 不变，所以内存态原样返回）。

### 4.2 `MigrationRegistry`

- `register` 做三道校验：`to <= from` → `Downgrade`；`to != from + 1` → `NonAdjacent`（跳版步骤一律拒绝）；同一 `(artifact, from)` 重复 → `DuplicateStep`。
- `plan_to(source, targets, shape, budget)` 按 artifact 逐个向上走**相邻步**，任一环缺失 → `MissingStep { tag, from, to, expected_next }`（报出"缺的是哪一跳"，而不是笼统的"不能迁移"）。
- 目标低于源 → `Downgrade`；源/目标的场景是否存在不一致 → `SceneTargetMismatch`；源版本不可读 → `Version(FormatError)`。

### 4.3 中间态不是已提交（类型层）

```rust
pub trait ArchivePhase { const COMMITTED: bool; }
pub struct StagedArchive  { /* 内存态，没有 generation/路径 */ }   // COMMITTED = false
pub struct CommittedArchive { generation, sequence, bytes_written, versions, usage } // COMMITTED = true
```

`StagedArchive` 只有一个字段：迁移后的 `ArchiveState` + 源/目标版本 + 用量，**没有** `generation`、没有路径、没有任何"已落盘"的访问器；`CommittedArchive` 的 `pub(crate) fn new` 只由 `CheckpointStore::migrate_with` 在 `rename` 之后调用。这就是"中间态不能被当成已提交"的机制：不是约定，是类型。

## 5. 不变量（每步迁移前后都校验）

`MigrationRegistry::validate(state, versions)`：

1. `SequenceAgreement`：有场景段时 `scene.sequence() == snapshot.sequence()`。
2. `SceneReferences`：用场景自己的 sectors/trees 重新 `SceneResidencySnapshot::new` 并与原对象逐字段相等（扇区/树的规范顺序、实例数与 binding 数一致）。
3. `FrameRoundTrip`：用**当前**编码器编码 → 解码 → 内容必须完全相等；当声明版本已是当前版本时，解码出的版本也必须等于声明版本（编码器只写当前版本，因此链未走到该版本时只比内容，见 `MigrationRegistry::validate`）。

任何一步失败 → `MigrationError::InvariantFailed { kind, tag }`，整链失败，磁盘零写入、内存输入不变（`execute` 接受 `&ArchiveState`，内部先 `clone`）。

## 6. 写盘策略

`CheckpointStore::migrate` / `migrate_with`：

1. `prepare_migration`（**只读**）：`load()` 最新完整代 → 取 `ArchiveVersions` → `ArchiveShape::of` → `registry.plan_to(...)`（目标 = 两个 artifact 的当前版本）。空则 `load()` 失败即 `MigrationError::NoCheckpoint`。
2. `registry.execute(...)` 在内存里跑完整条链并逐步校验 → `StagedArchive`。
3. `encode_generation` **按当前版本全量编码**（迁移结果绝不写成 delta：delta 会带旧 payload 布局，且会让"迁移"变成一次隐式的版本混写）。
4. 字节预算与实际编码长度比较（§7）——仍在写盘前。
5. `next_generation()` → 保留集 = **源链 ∪ {新世代}**（源链来自 `committed_chain`：沿 manifest 回溯 `reconstruct` 的 `chain`），`prune_keep` → `write_atomic(<base>.g<N+1>)` → `write_atomic(<base>.manifest)`。

因此：

- **绝不原地改写旧世代**：迁移只写 `g<N+1>` 与清单；旧世代的字节在迁移前后逐字节相同（测试用目录快照断言）。
- 保留策略仍是 2 代（`RETAINED_GENERATIONS`），但因为源可能是 delta 链，保留集取"源链 + 新世代"，避免迁移把链的 base 裁掉。
- `migrate_dry_run` 只跑步骤 1 并把 `MigrationPlan` 返回（`steps`、`source`、`targets`、`usage`），磁盘零写入。
- `AlreadyCurrent`：`plan.is_empty()` 时立即返回 `MigrationOutcome::AlreadyCurrent { versions }`，不建目录、不写文件。

另外 `incremental_plan` 增加一条守卫：**base 不是当前版本时不写 delta**，改为写全量世代。否则旧版本的 base 会被"新 delta 包旧 payload"覆盖，迁移路径永远跑不到。

## 7. 预算（fail-closed，全部在写入前）

`MigrationBudget { max_steps, max_work, max_bytes }`，默认 `8 / 4_000_000 / 128 MiB`；比较是严格的（等于接受，多一即拒），所以"预算减一即拒"可直接用作证据。

- `max_steps` / `max_work`：在 `plan_to` 与 `execute` 的每一步累积后检查（`MigrationLimit::Steps` / `Work`）。
- `max_bytes`：**不与估算值比较**。`MigrationUsage::bytes` 是 `ArchiveShape` 的保守估算，payload 里有变宽值（`Bytes`/`Integer` 可变长），估算要么过松（拒绝本可成功的迁移）要么出错；因此字节上限只在写盘前与实际编码长度比较（`MigrationLimit::Bytes`），实测中估算 328B 而真实 208B 的场景确实出现过，按估算判断会误拒。

## 8. 恢复路径的 fail-closed 不变

迁移能力**没有**削弱既有恢复语义，只把"版本不可读"接进同一套分类：

- 可修复的损坏（长度/CRC/解码/sequence 不符/场景段损坏/delta 链损坏）仍是 `CheckpointFallback`，恢复继续回退上一完整代。
- 版本不可读（`UnsupportedVersion`，或 `CodecError::UnsupportedVersion`）是 `GenerationParse::Fatal` → `CheckpointError::Format`，恢复**不回退**，`save` 也不会覆盖新版本存档（`incremental_plan` 只把 `Delta` 类错误降级为"写全量"，其它错误原样上抛）。

## 9. 证据（`text/unit/format_tests.rs` + `text/unit/migration_tests.rs`）

历史存档由 `text/unit/archive_fixtures.rs` 手工构造：用当前编码器产出帧，再改写版本升级所移动的 header 字段（payload 与 CRC 不变，所以这正是 v1 写者会写出的字节），并写出真实的 `PWCM` 清单。

| 证据 | 测试 |
| --- | --- |
| v1 存档迁移后与"直接用 v2 写一遍"逐字节相同、旧世代不变 | `legacy_archive_migrates_to_byte_identical_current_generation` |
| 缺步骤（v1→v3 直跳）被拒且磁盘零写入 | `missing_step_blocks_a_jump_and_writes_nothing` |
| 迁移中途失败（注入失败步骤）后旧世代与清单逐字节不变 | `failed_step_leaves_generation_and_manifest_byte_identical` |
| 来自更新版本被拒且不降级（load 与 save 双路径） | `archive_from_newer_build_is_refused_and_not_downgraded` |
| 中间态不能被当成已提交（类型层 + 内存态零写入） | `staged_migration_is_not_a_commit` |
| 预算减一即拒（steps / work / 真实字节） | `budget_one_unit_short_fails_closed_before_any_write` |
| dry run 只读、真实迁移才写 | `dry_run_plans_the_chain_and_writes_nothing` |
| 已是当前版本则 no-op | `current_archive_migration_is_a_no_op` |
| 版本三段语义、两帧多版本解码 | `format_tests` 11 个用例 |

"零写入"用 `DirSnapshot` 断言：目录 mtime + 每个文件的 `(name, len, mtime, bytes)` 全部相等，连"建了临时文件又删掉"也会因目录 mtime 变化被抓到。

## 10. 未完成边界

- 迁移步骤目前只有 v1→v2 一对（本版本只引入 v2）；`register` 已经能承载任意相邻链，加 v3 只需注册 `v2→v3` 两个 step 并把 `FormatTag::current()` 改成 v3。
- 迁移不做"逐代重放校验"的交叉验证（例如迁移后的全量快照与"v1 载荷 + 迁移函数"重算的结果对比），只做 §5 的三条结构性不变量；若后续 payload 真正变形，需要补一条"语义等价"检查。
- 清单仍是 40 字节 v1 布局（`MANIFEST_VERSION = 1`）：manifest 里没有版本字段，因为它记录的是"文件字节数与 CRC"，与帧内版本无关；清单 v2 仍是 `PLANNED`。
- 迁移不并发安全（与 `save` 一样依赖单写者）；跨进程锁仍是 `PLANNED`。
