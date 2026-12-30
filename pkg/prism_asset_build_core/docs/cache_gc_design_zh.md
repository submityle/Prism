# 资产缓存放量管理与垃圾回收（中文设计）

本文描述 `prism_asset_build_core` 中的缓存维护层：`inventory`（盘存）与 `gc`（计划、执行、恢复）。
增量重建与事务发布见 `incremental_rebuild_design_zh.md`，本层只做一件事——在不破坏已提交状态的前提下，
把「只增不减」的 CAS 与 revisions 收敛到一个可配置的容量上限内。

## 1. 背景与缺口

缓存根目录下已有的布局（`RevisionStore`）：

| 路径 | 含义 |
| --- | --- |
| `cas/<2 hex>/<62 hex>` | 内容寻址 blob，`hex[..2]` 为分片目录 |
| `revisions/<rev>.manifest` | 已提交构建清单（资产 → 内容哈希） |
| `revisions/<rev>.publication` | 已提交运行时发布描述（容器字节不在 CAS 内） |
| `runtime/<rev>/**` | 该 revision 的运行时打包目录 |
| `CURRENT` | 8 字节 LE 的当前 revision |
| `transactions/journal.bin` | 准备/提交/中止记录 |
| `.publish.lock` / `.build-output.lock` | 发布排他锁 / 构建输出共享锁 |

在此之前没有任何容量管理：CAS 与 revisions 只增不减，构建目录无限膨胀（本机可用磁盘约 10 GiB，这是真实痛点）。
既有的 `RevisionStore::sweep_unreachable_cas` 只做「不可达即删」，没有容量目标、没有确定性报告、
不处理 revision 元数据，且直接 `remove_file`（非崩溃安全）。本层是它的超集。

## 2. 盘存（`src/inventory.rs`）

### 2.1 受管范围

`AssetInventory::scan(root, &InventoryPolicy)` 一次遍历，把目录切成六类：

- `blobs`：每个 CAS blob 的 `hash`、`byte_len`、`last_access`、`access_source`、`referenced_by`；
- `revisions`：每个 `revisions/<rev>.manifest`（外加可选的 `publication_bytes`、`runtime` 目录的文件数与字节）；
- `orphan_runtime`：有 `runtime/<rev>/` 却没有清单的目录（任何 revision 都不可达）；
- `markers`：`gc/markers/<rev>.in-progress` 及其是否 live；
- `quarantined`：`gc/quarantine/**` 中遗留的文件数与字节；
- `pending_publications` / `missing_references` / `unrecognized_entries` / `malformed_access_records`。

遍历受 `InventoryPolicy{max_entries_per_directory, max_depth}` 约束，超出即 `InventoryError::ExceededDirectoryEntries`，
不会因为一个畸形目录把内存打满。

### 2.2 引用判定（唯一真值来源）

**不读 journal 猜状态，只认已提交清单。** 对每个存在的 `revisions/<rev>.manifest` 调
`RevisionStore::read_committed_manifest(root, rev)`：

- 成功 → 该 revision 已提交，`manifest.entries` 里的 `content_hash` 就是它的引用集；
- 失败（journal 未绑定 / 清单损坏）→ 记入 `pending_publications`，其引用集「未知」。

`pending_publications` 非空时，`plan` 整体 defer（`GcDeferral::PendingPublication`）并清空删除集：
在引用未知的情况下不猜、不删，这是安全方向。`missing_references` 统计「某个已提交 revision 引用、
但 CAS 里找不到」的哈希数量，非空时 `plan` 直接 `GcError::Inconsistent` 而非继续删除。

`referenced_by` 是反查索引：一个 blob 可被多个 revision 引用，只有全部引用者都不在保留集时才可删。

### 2.3 最后访问信息

本机 macOS/Linux 普遍 `noatime`/`relatime`，`atime` 不可信。因此 `last_access` 取两者较大值，并在
`access_source` 中记录来源：

- `AccessSource::Modified`：blob 文件的 `mtime`；
- `AccessSource::Recorded`：`gc/access.log` 中的显式记录（每行 `<64 hex> <nanos>`，由
  `record_access(root, hashes)` 追加）。

显式记录的写入是「逐行追加 + 单次 `write_all`」，不做读改写，因此多进程并发追加不会互相覆盖；
解析时按哈希取最大值，重复行与乱序行都无害（坏行计入 `malformed_access_records` 而不失败）。

### 2.4 确定性报告与指纹

- 所有集合都是 `BTreeMap`/`BTreeSet` 或显式 `sort_by`（blob 按哈希、revision 按编号、目录项按文件名），
  输出与 `readdir` 顺序无关；
- `canonical_bytes()` 以 `PRISM-CACHE-INVENTORY\0\x01` 开头，按固定字段序编码（长度前缀，不是 `Debug` 输出）；
- `fingerprint()` 覆盖全部受管事实（含 `mtime`、`last_access`）；
- `identity_fingerprint()` 刻意排除 `mtime` 与 `scanned_entries`，只描述「有哪些文件、多大、被谁引用」，
  因此同一份内容放在不同路径下指纹相同，可直接用于跨机器比对。

## 3. GC 计划算法（`src/gc.rs`）

`plan(root, &GcPolicy)` 是纯函数式步骤：读盘 → 计算保留集 → 计算删除集 → 检查预算 → 算出计划指纹。
它不写任何东西，所以「dry-run」与真实执行走的是同一段代码。

### 3.1 保留集

```
base     = {CURRENT} ∪ {标记保护且仍生效的 revision}
retained = base ∪ {最新 retain_revisions 个已提交 revision}
```

`CURRENT` 永远保留（它决定 store 能否 `open`）。标记保护见第 6 节。
`retain_revisions` 默认 `1`，即默认只留当前版本。

### 3.2 容量驱动驱逐

容量目标只作用于 `retain window = retained - base`——**`CURRENT` 与标记保护项永远不进驱逐范围**：

```
while retained_bytes(retained) > max_total_bytes:
    oldest = window 中最旧的 revision          # 升序，最旧先出
    if window 为空: capacity_unmet = true; break
    从 retained/window 中移除 oldest
```

`capacity_unmet` 是「目标不可达」的显式标记：上限压到比 `CURRENT` 单独占用还小时，报告如实说明
「已裁到只剩不可驱逐的部分」，而不是假装成功。

### 3.3 删除集构造

按此顺序追加，最后按 `(phase, relative_path)` 排序：

1. **被驱逐 revision 的元数据**（`phase 0`）：`manifest`，有则加 `publication`；
2. **孤儿 runtime 目录**（`phase 1`）：`runtime/<rev>/` 整棵树（`Tree` 条目，带文件数与字节）；
3. **不可达 blob**（`phase 2`）：没有任何保留者引用、且年龄 ≥ `min_blob_age` 的 CAS blob。

`min_blob_age` 存在的理由：一个刚被 `put` 进 CAS、尚未发布（清单还没提交）的 blob 在盘存里看着像孤儿，
年龄下限让它躲过这一轮（提交前的窗口期）。

### 3.4 计划指纹与 dry-run 一致性

`canonical_bytes()`（`PRISM-CACHE-GC-PLAN\0\x01` 前缀）编码：盘存 identity 指纹、全部策略字段、
`retained`、`evicted`、每个删除条目的 `(phase, kind, relative path, files, bytes)`、四项需求、deferral。
`fingerprint = BLAKE3(canonical_bytes)`。

`apply` 的前置动作：重扫目录 → 比 `identity_fingerprint` → 用同一策略重算计划 → 比 `fingerprint`。
任一处不同即 `GcError::Changed`，**零写入**。这保证「dry-run 说删这些」与「真实执行删这些」是同一个集合，
也保证一个陈旧计划不会被套用到已经变化的目录上。

## 4. 执行与崩溃安全

### 4.1 两阶段：先 rename 到隔离区，再 unlink

```
gc/quarantine/<plan fingerprint 前 16 hex>/<原相对路径>
```

`apply` 对每个计划条目 `fs::rename(root/<rel>, quarantine/<fp>/<rel>)`，全部搬完、逐级 `sync` 之后
才统一 unlink（`empty_quarantine`）。因此任一时刻每个文件要么完整在旧位置、要么完整在隔离区：

- 删元数据在前、blob 在后（`phase` 顺序）→ **中断不可能让某个保留 revision 缺 blob**；
- 搬到一半失败 → 返回 `GcError::DeletionFailed{moved, cause}`，已搬走的文件留在隔离区，
  被引用 blob 全在原位，`RevisionStore::open` 仍然成功。

失败不会「部分成功却报告成功」：`GcReport` 只在全部搬迁与清理完成后才返回。

### 4.2 中断后的状态

注入中断后的真实断言（见第 8 节）：CURRENT 的 blob 存在、store 可 `open`、`missing_references()` 为空、
隔离区里躺着已搬走的元数据。也就是说「半删」被结构化排除了——不存在既不在原位也不在隔离区的文件。

### 4.3 `recover`

`recover(root)` 只清空 `gc/quarantine/**`（那里只可能是本模块搬进去的垃圾），返回 `(files, bytes)`。
`apply` 在开始时也会先 `empty_quarantine`，并把清理量记进 `GcReport.recovered_files/recovered_bytes`，
所以中断过的目录下次运行会自愈，而不是需要人工介入。

### 4.4 陈旧计划

见 3.4：`GcError::Changed` 是 fail-closed 的，调用方必须重新 `plan` 再 `apply`。

## 5. 四项预算（fail-closed）

`GcBudget{max_files, max_bytes, max_deletions, max_work}`，`u64::MAX` 表示不约束（`unbounded()`）。
`plan` 在**任何写入之前**检查四项，超限即 `GcError::BudgetExceeded{field, configured, required}`：

| 预算 | `required` 的语义 |
| --- | --- |
| `files` | 本次扫描观察到的受管文件数（`managed_files()`）——读盘规模 |
| `bytes` | 计划删除的总字节 |
| `deletions` | 计划删除的文件数（`Tree` 按树内文件数计） |
| `work` | `scanned_entries + 2×deletions + quarantined_files`（扫描 + 搬迁 + 清理的工作量估算） |

「超限就拒绝」而不是「删到预算为止」：后者会让一次运行的结果依赖预算边界，破坏可预测性；
fail-closed 则是「要么完整执行，要么零改动」。集成测试逐个字段「减一」验证拒绝且目录零改动。

## 6. 并发与「正在构建」

不假设单进程独占。保护机制是标记文件 + 咨询锁双保险：

- `BuildInProgressGuard::acquire(root, rev)` 创建并**持有** `gc/markers/<rev>.in-progress`，
  用 `fs4` 的 `try_lock_exclusive` 加排他锁；同 revision 已被别的进程/句柄持有时返回
  `GcError::Marker(WouldBlock)`——构建方据此拒绝并发构建同一版本；
- 盘存用**同一把锁**的 `try_lock_exclusive` 判定标记是否 live（拿得到说明持有者已消失）；
- 默认 `reclaim_stale_markers = false`：**只要标记存在就保护该 revision**，即使持有者已崩溃。
  这是崩溃后的安全方向（漏收而非误删）；需要回收陈旧标记时必须显式打开该选项。

`Drop` 释放锁并删除标记文件（`release()` 之前 `armed` 才会删），异常路径不会留下永久保护。
`exclusive_usage(root)` 给出每个 revision 独占的字节数（该 revision 引用、别的 revision 都不引用的 blob 之和），
给上层做「回收哪个版本收益最大」的排序依据。

`GC` 与 `sweep_unreachable_cas` 的既有构建锁互不嵌套：`apply` 不碰 `.publish.lock`，
`recover`/`empty_quarantine` 也不拿构建锁，因此不会形成 build ↔ GC 锁环。

## 7. 公开 API

```rust
// inventory
AssetInventory::scan(root, &InventoryPolicy) -> Result<AssetInventory, InventoryError>
AssetInventory::{current, revisions, blobs, markers, orphan_runtime, quarantined,
                pending_publications, missing_references, totals, blob, revision,
                canonical_bytes, fingerprint, identity_fingerprint,
                retained_bytes, exclusive_bytes, managed_bytes}
record_access(root, hashes) -> Result<(), InventoryError>
blob_digests(root) -> Result<Vec<ContentHash>, InventoryError>
blob_path(root, hash) -> Option<PathBuf>

// gc
plan(root, &GcPolicy) -> Result<GcPlan, GcError>
apply(root, &GcPlan) -> Result<GcReport, GcError>
recover(root) -> Result<(u64, u64), GcError>
exclusive_usage(root) -> Result<BTreeMap<BuildRevision, u64>, GcError>
BuildInProgressGuard::{acquire, revision, path, release}
marker_path(root, revision) -> PathBuf
quarantine_path(root) -> PathBuf
```

`src/transaction.rs` 唯一的改动：`sweep_unreachable_cas` 遇到已提交 journal 记录但清单文件
**不存在**（被本层裁掉）时跳过该 revision，而不是报 `"committed manifest is unavailable for CAS GC"`。
其它错误仍然硬失败。`RevisionStore::open` 不要求所有历史清单存在（只校验 `CURRENT` 与 pending），
所以裁剪元数据不会破坏打开路径。

## 8. 可执行证据

`text/integration/cache_gc_evidence.rs`（7 个测试）与 `text/integration/cache_gc_crash_safety.rs`（3 个测试）：

| 证据 | 测试 |
| --- | --- |
| 小目录：CAS + 2 revisions，逐文件断言被驱逐者的孤儿 blob 被删、被引用 blob 保留 | `small_directory_collects_only_the_evicted_revisions_orphans` |
| 容量驱动：上限压到只够 1 个 revision，保留最新、删其余，dry-run 与真实执行逐路径一致 | `capacity_target_admits_one_revision_and_the_dry_run_matches_the_run` |
| 崩溃安全：删除中途注入 `EACCES`，目录仍一致，被引用 blob 全在，可恢复并收尾 | `an_interrupted_collection_leaves_a_consistent_directory` |
| 恢复只清隔离区 | `recovery_removes_only_quarantined_leftovers` |
| 四项预算各减一被拒且目录零改动 | `each_budget_rejects_one_unit_below_demand_without_writing` |
| 两遍确定性（报告与删除集指纹相同、跨路径 identity 相同） | `two_scans_of_one_state_are_byte_identical_and_path_independent` |
| 并发/锁定：正在构建标记保护其 revision（跨独立 `open`） | `a_build_marker_protects_its_revision_across_independent_opens` |
| 陈旧计划被拒 | `a_plan_is_refused_once_the_directory_changed` |
| 访问记录抬高 last_access | `access_records_raise_the_reported_last_access` |
| 盘存总量覆盖每一个受管字节 | `inventory_totals_account_for_every_managed_byte` |

崩溃注入不用 `#[cfg(test)]` 的 fault 注入（集成测试拿不到），而是用真实文件系统语义：
把目标 blob 的分片目录 `chmod 0o500`，`rename` 得到 `EACCES`，不改目录内容、不污染指纹；
断言后恢复 `0o755` 并走 `recover` + 后续 `plan/apply` 收尾。

## 9. 真实数字

- `cargo test -p prism_asset_build_core --offline`：**618 passed / 0 failed**（本层新增 10 个；改动前基线 608 passed / 0 failed）。
- `cargo fmt -p prism_asset_build_core -- --check`：通过。
- `cargo clippy -p prism_asset_build_core --all-targets --no-deps --offline -- -D warnings`：
  本层文件（`src/gc.rs`、`src/inventory.rs`、`text/integration/cache_gc_*.rs`）**零告警**；
  该 crate 既有代码仍有 866 处既有告警（`missing_docs` 为主，见第 10 节），未修，故该命令整体仍失败。

验证命令（隔离 target，结束即删）：

```sh
CARGO_TARGET_DIR=/private/tmp/prism-t-agc CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
  cargo test -p prism_asset_build_core --offline
cargo fmt -p prism_asset_build_core -- --check
CARGO_TARGET_DIR=/private/tmp/prism-t-agc ... cargo clippy -p prism_asset_build_core --all-targets --no-deps --offline -- -D warnings
rm -rf /private/tmp/prism-t-agc
```

## 10. 边界、未完成与决策点

**边界**

- 删除的粒度是「文件」与「整棵 runtime 目录」，不做部分截断；
- 容量目标只统计保留集的 blob 字节 + revisions 元数据 + runtime 字节（`retained_bytes`），
  不含隔离区（隔离区在下一轮开始即被清空）；
- `pending_publications` 非空时整轮 defer，宁可不回收也不猜引用；
- 已提交清单被裁掉的 revision 无法再被 `read_committed_manifest` 校验，
  这对 `RevisionStore::open` 与 `sweep_unreachable_cas` 都是可接受的（见第 7 节改动）。

**尚未完成**

- 没有跨进程的「GC 单例」（两个进程可能同时 `apply` 同一目录）：靠 `apply` 的指纹复核把竞争窗口压到
  「重算计划到第一次 rename」之间，但没有全局 GC 锁；
- `exclusive_usage` 只给数据，没有内建的「按收益排序驱逐」策略；
- 陈旧标记的自动回收需要调用方显式 `reclaim_stale_markers = true`，没有基于时间的超时。

**决策点**

1. **只认清单，不认 journal**：盘存宁可 defer 也不推断未提交事务的引用集——安全性优先于回收率。
2. **`retain window` 与 `base` 分离**：容量目标只能裁「最新 N 个」这一段，`CURRENT` 和标记保护项永不驱逐，
   免得容量配置把 store 弄成打不开的状态。
3. **rename 而非 `remove_file`**：既有 `sweep_unreachable_cas` 直接删除；本层选 rename + 隔离区，
   代价是多一次元数据操作，换来「中断即一致」。
4. **预算按「整单需求」而非「逐项消耗」**：超限直接拒绝，保证结果与预算边界无关。
5. **默认保守的标记语义**：`reclaim_stale_markers=false`，崩溃后宁可少回收，也不删一个可能正在构建的版本。
