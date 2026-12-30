# prism_scene 模块设计（中文）：行级 reload diff

本文是 `pkg/prism_scene` 的**模块级**设计补充，只覆盖仓库根
`docs/prism_scene_design_zh.md` §13 尚未展开到「接口与不变量」层面的部分：起
`v0.12.0` 的**行级变更元数据**（`row_diff`），即把仓库根设计里那句

> reload diff … 变化仍按整 archetype group 保守标记（列 ABI 未声明通用行宽，
> 当前无法对任意 opaque payload 做安全逐行 diff）

从 PLANNED 变成 SHIPPED 的那一层。系统级语义（模板/实例/嵌套/驻留的整体模型）
仍以仓库根设计文档为准；本文只补齐四件事：行宽从哪来、摘要为什么这么选、保守性
方向如何单向成立、以及拒绝与回退的完整清单。

模块入口在 `pkg/prism_scene/src/row_diff.rs`，`#[cfg(feature = "materialize")]`。
它**不**读世界、**不**写世界、**不**新增写入原语：输入是两个
`plan_codec::PlanView` 加一张调用方声明的行宽表，输出是一份可断言的
`RowChangeSet`。真正落地的写入仍由 `entity_update` 完成。

---

## 1. 三条契约

`row_digest` 与 `diff_rows` 是纯函数，文档里承诺且由测试覆盖的三条性质：

1. **不猜行宽**。任何列的行宽只能来自 `RowWidths`（调用方声明）。表里没有、或
   声明的 `RowLayout` 不可用（`size == 0`、`alignment == 0`、非 2 的幂、`size`
   不是 `alignment` 的倍数），该列直接让整组回退，绝不按「猜一个宽度」继续。
2. **只细化，不漏报**。行级结果对同一份输入的脏行集合，必须是整组策略脏行集合
   的子集；`needs_rewrite()` 为真的组，其全部下一修订行都在脏集合里。
3. **可复现**。组顺序、行顺序、输入顺序无关；同输入两遍逐位相同。

## 2. 行宽从哪来：`RowWidths`

列载荷在 wire 格式里只有「字节长度」，没有行宽——这正是仓库根设计记录的那个缺
口，也是 `materialize::RowLayout` 存在的原因：行宽是**物化器注册时**由调用方给
出的 ABI，不在字节里。因此 `RowWidths` 的唯一合法来源，就是物化时注册的同一份
`RowLayout`：

```rust
let widths = RowWidths::new()
    .with(ComponentTypeId::of::<Payload>(), RowLayout::new(8, 4));
```

- 键是 `ComponentTypeId`（与列目录、`ArchetypeSignature` 同一空间），不是
  `ComponentId`：本 crate 默认不启用反射，列目录里只有前者。
- 内部 `(ComponentTypeId, RowLayout)` 排序 + 二分查找；**同一组件重复声明时以最
  后一次为准**（`with` 是覆盖语义，方便上层把默认表与局部覆盖拼起来）。
- `RowWidths::layout(component) -> Option<RowLayout>` 是唯一查询口；`diff_rows`
  只在这里取宽度，别处不出现 `size` 的推导。
- 合法性判据与 `materialize_plan` 完全一致（`usable_width` 一条函数），所以
  「物化器接受的 ABI」与「diff 敢切行的 ABI」是同一个集合，不会出现一边能物化
  一边不敢切行的分裂。

## 3. 摘要选型：双通道 FNV-1a-64 ⇒ `u128`

```rust
pub fn row_digest(bytes: &[u8]) -> u128 {
    // (FNV-1a-64 lane A: offset 0xcbf2_9ce4_8422_2325, prime 0x0000_0100_0000_01b3)
    // (FNV-1a-64 lane B: offset 0x9e37_79b9_7f4a_7c15, prime 0xff51_afd7_ed55_8ccd)
    // result = (a << 64) | b, row length mixed into both lanes first
}
```

理由，按重要性排序：

- **零新依赖**。本 crate 在 `--offline` 下构建，`blake3` 不可用，而任务禁止改
  `Cargo.toml`。选一个纯字节函数是唯一能真实编译、真实测试的选择。
- **确定性**。不用 `DefaultHasher`（`SipHasher13` 的 key 随进程/随机源变化）、
  不看地址、不看时钟；同一段字节在任何机器、任何版本、任何运行都给出同一个
  `u128`，因此「两遍逐位相同」可以真的断言，而不只是"应该"。
- **两通道而不是一通道**。有效位宽 128：单通道 64 位在千万行规模上偶然碰撞概率
  已经进入工程可见区间，而一次「误判为未变化」正是本任务唯一不能接受的错误方
  向。两条 lane 用不同的 offset/prime，输出位宽翻倍，代价是两倍字节遍历。
- **长度先混入**。行长度参与摘要，避免「短行为长行的前缀」这类结构性歧义；虽然
  `IrregularColumn` 已经保证同列内行宽一致，但摘要自身不依赖调用方的前置检查。

诚实的边界：**这不是密码学摘要**。它抗的是偶然碰撞，不抗对抗性构造。行级 diff
的正确性从不依赖「碰撞在数学上不可能」，而依赖下面两条工程兜底：碰撞只会让状态
变成「误判未变化」——这正是 `text/unit/row_diff.rs`
里那个用常量摘要做的反例所演示的失败方向；而摘要函数是模块内唯一可注入点
（`diff_rows_with`，`pub(crate)`），所以测试能同时证明「好摘要能分辨」与「坏摘
要会被抓到」。

## 4. 两遍结构：拒绝永不产半份结果

`diff_rows` 与 `diff_rows_with` 分两遍，**第一遍完全不哈希任何字节**：

1. **定价遍（只读元数据）**：`group_metas` 把两侧的组规约成
   `(signature, sorted locals, irregular 标记)`，`pair_groups` 按
   `(signature, sorted locals)` 配对，`paired_plan` 逐列做行宽/字节长度检查，同时
   累加 `RowDiffCost` 并记录回退原因。本遍只碰 `locals`、`columns.len()`、
   `bytes.len()` 与 `RowWidths`。
2. **预算检查**：按 `RowDiffScope::ALL` 的固定顺序（`Rows` → `DigestBytes` →
   `Work` → `Entries`）逐项比较，第一项超限即 `Err(RowDiffReject{scope, limit,
   required})` 返回。
3. **产出遍**：只有全部预算通过后才 `emit_pair` → `compare_rows` → 哈希。因此
   「被拒绝」与「有结果」之间没有第三种状态，调用方拿到的 `RowChangeSet` 要么不
   存在，要么是完整的。

顺序是刻意的：先查便宜且最能提前否定的 `Rows`，再查唯一与字节量相关的
`DigestBytes`，最后才是 `Work` / `Entries`；错误里带回 `limit` 与 `required`，
调用方不必重跑就能知道差多少。

## 5. 保守性方向：单向细化

方向只有一个：**行级脏集合 ⊇ 该组必须重写的行**，且 **⊆ 整组策略会标脏的行**。

| 情形 | 整组策略 | 行级结果 |
|---|---|---|
| 配对成功、所有列可切行 | 整组脏（`next` 全部行） | `changed` 是精确子集，`unchanged` 剩余 |
| 任一回退触发 | 整组脏 | 整组脏（`changed ∪ added == next` 全部行） |
| 只在 `previous` 出现 | 整组脏（标脏） | `removed` 列出，`needs_rewrite() == false` |
| 只在 `next` 出现 | 整组脏 | `added` 列出，`needs_rewrite() == true` |

「不漏」的保证落在两处，都是构造性的而不是事后检查：

- **回退即全脏**。`emit_pair` 在 `plan.fallback.is_some()` 时把「两侧共有的行」
  全部放进 `changed`、把「只在 next 出现的行」放进 `added`，于是
  `changed ∪ added` 恰好等于 `next_locals`，且一行只出现在一个列表里
  （`plan.added` 二分排除，不会重复计数）。
- **未知行按变化处理**。`row_bytes` 取不到整行时（长度不是行宽整数倍等），比较
  视为「不同」而不是「相同」。方向写死在代码注释里：保守性禁止把未知判为未变化。

`needs_rewrite()` 是给调用方的唯一判据：`changed` 或 `added` 非空即为真；纯
`removed` 的组不需要写，但它的行仍被点名，调用方可以只做回收。

行身份用 `LocalEntityId`，**不是**列内下标：`compare_rows` 把两侧
`(local, row_index)` 各自排序后 zip，因此「同一批实体在另一修订里换了声明顺序」
不会被误判为变化（`the_diff_is_bit_identical_across_runs_and_input_orders` 覆盖
这一条）。

## 6. 回退原因清单

`RowFallbackKind` 六个变体，全部在定价遍产生、按 `(kind, component)` 计数：

| 变体 | 触发条件 | `component` |
|---|---|---|
| `MissingRowWidth` | `RowWidths` 里没有该列 | 该列组件 |
| `InvalidRowWidth` | `RowLayout` 不可用（`size == 0`、`alignment == 0`、非 2 的幂、`size % alignment != 0`） | 该列组件 |
| `IrregularColumn` | `bytes.len() != rows * size` | 该列组件 |
| `IrregularGroup` | 列数与 signature 不符 / 列序与排序后的 signature 不符 / 同一 `(signature, sorted locals)` 在一侧出现多次（配对歧义）/ 同签名同行的两侧列组件不一致 | `None` |
| `RowCountChanged` | 已配对的两组行数不同 | `None` |
| `LocalSetChanged` | 行数相同但 `locals` 集合不同 | `None` |

计数接口：`fallbacks() -> &[(RowFallback, usize)]`（规范排序）、
`fallback_count(fallback)`、`fallback_count_of(kind)`、`fallback_total()`。同一组
只记一条（先触发的那个），因此 `fallback_total() <= groups().len()`，「每组回退
原因唯一」可用断言而非猜测。

`IrregularGroup` 里那条「配对歧义」值得单列：`PlanView::validate()` 不禁止两个组
共享同一 signature，而组内 `locals` 也可能相同；这种输入无法判定「哪个组配哪
个」，于是两组都回退，`fallback_count_of(IrregularGroup) == 2`。

## 7. 四项预算与定价表

`RowDiffBudget { max_rows: 1_048_576, max_digest_bytes: 64 MiB, max_work:
4_194_304, max_entries: 1_048_576 }`，四项各自 `scope.used(cost)` 比较，`used >
limit` 即拒。定价（设配对 `p` 覆盖 `prev_rows` / `next_rows` 行与
`prev_columns` / `next_columns` 列）：

| 范围 | `used(cost)` | 含义 |
|---|---|---|
| `Rows` | `Σ (prev_rows + next_rows)` | 两个修订里被行级判定的行总数 |
| `DigestBytes` | `Σ 2 × prev_rows × Σ sizes`（仅行级配对的组） | 真实要哈希的字节数 |
| `Work` | `Σ (1 + prev_columns + next_columns + prev_rows + next_rows)` | 遍历组 × 列 × 行 |
| `Entries` | `Σ (1 + next_rows + removed_rows)` | 结果条目：组记录 + 行记录 + 删除行 |

`Rows` 与 `DigestBytes` 分开而不是合成一项，是因为二者回答不同问题：前者是「放宽
到多少行」，后者是「愿意为摘要付多少字节」；一次 4 行 × 8 字节的判定是
`rows = 8`、`digest_bytes = 64`，而一次全回退的同规模判定仍是 `rows = 8`、`digest_bytes = 0`
——回退不付摘要费，这正是「先定价后哈希」的收益。

四项都 fail-closed：`used > limit` 拒绝，绝不截断、绝不返回部分结果。测试对每个
scope 各减一后断言被拒且错误里 `limit == used - 1`、`required == used`，并断言
`limit == used` 时接受（边界是闭区间）。

## 8. 确定性

三处排序固定了全部自由度：

- **组输出顺序**：`groups.sort_unstable_by((signature, previous_locals, next_locals))`，
  与 `PlanView.groups` 的声明顺序无关。
- **配对**：`pair_groups` 先把两侧各自按 `canonical_order = (signature, sorted
  locals)` 排序，再按该键合并，因此「两个修订把组写在不同位置」不影响配对结果。
- **行顺序**：`compare_rows` 内部对 `(local, row_index)` 排序；输出的
  `unchanged` / `changed` / `added` / `removed` 全部按 `LocalEntityId` 升序。

`fallbacks` 经 `canonical_counts` 规范排序（先按 `kind`，再按 `component` 的
`Option` 序）。因此 `RowChangeSet` 的 `Eq` 就是「逐位相同」，测试直接
`assert_eq!(first, second)`、`assert_eq!(first, third)`（组顺序反转）与
`assert_eq!(ascending, descending)`（行顺序反转）。

## 9. 与 `plan_hot_reload` / `update_scene_tree` 的联动

热重载计划新增两个可选输入与一个可选输出：

- `ReloadRequest::with_row_widths(&RowWidths)`：给出 ABI 才做行级判定；不给则
  `ReloadPlan::row_diff() == None`，行为与 v0.11.0 完全一致（既有 12 项测试一行未
  改）。
- `ReloadRequest::with_row_budget(RowDiffBudget)`：行级判定的四项预算。
- `ReloadPlan::row_diff() -> Option<&RowChangeSet>`：计划自足地带着行级结果。

行级判定在 `validate_schema` 之后、`StructureDelta::between` 之前执行，且是
**计划全局**的一次性判定（一份模板 = 一个 `PlanView` 对），而不是逐实例：同一模
板的所有实例共享同一份行级答案，与实例数量无关。拒绝映射为
`ReloadRejectReason::RowBudget { reject }`，`ReloadReject::instance == 0`（该拒绝
不属于任何实例，发生在实例循环之前）。

写入侧不改任何东西：`RowChangeSet` 只告诉调用方「哪些行要重写」，调用方按它组
装 `UpdateCandidate`。测试
`row_level_writes_reach_the_same_world_as_a_whole_group_rebuild` 把这条链走完：
同一个 `SceneTreeSpawn` 上，一次只写 `dirty_rows()`（`total_slots() == 1`）、一次
写全部 4 行（`total_slots() == 4`），两者的
`(local, entity bits, value, target_bits)` 快照与「从下一修订的字节重新物化」逐位
相同。这才是「未变化行没有被重写」的可观测证据——不是断言调用方遵守约定，而是
断言遵守约定与不遵守约定到达同一个世界。

## 10. 未完成边界与决策点

边界（明确不做，留给后续）：

- **不往嵌套实例下钻**。行级判定以一份模板的 `PlanView` 为粒度；嵌套实例有各自
  的模板与视图，需要上层按实例分别调用（`plan_hot_reload` 已经是逐实例分类，行级
  答案对同模板实例是共享的）。
- **不物化、不解码**。行只被切片与哈希，不 reinterpret 任何字节；因此它对
  `#[repr(C)]`、对齐、字段顺序一无所知，也不需要知道——这正是「不假设行语义」。
- **不提供字节级补丁**。`RowChangeSet` 只给行身份，不给「第几字节到第几字节」；
  生成补丁需要列语义，属于调用方。
- **不做跨修订的行身份对齐**。行身份就是 `LocalEntityId`；两个修订若重排了
  local 的语义（同 id 换了实体），本模块看不到，也不声称能看出来。
- **摘要非密码学**（见 §3）。抗偶然碰撞，不抗构造。

决策点（可被推翻，但推翻需要连带的证据）：

1. **双通道 FNV-1a-64 vs blake3**：选前者是因为 `--offline` + 禁改
   `Cargo.toml`；若将来允许引入依赖，换成 blake3-128 只需替换 `row_digest` 与
   文档，`diff_rows_with` 的注入点保证测试不用改。
2. **配对键 = `(signature, sorted locals)` 而非顺序**：顺序配对在「组顺序变化」时
   会退化成整组回退，而顺序不是语义。
3. **`removed` 组 `needs_rewrite() == false`**：写集合的语义是「要写什么」，删除
   不需要写；但行仍被点名，因为调用方可能要做回收。
4. **`InvalidRowWidth` 与 `MissingRowWidth` 分开计数**：前者是调用方的 ABI 声明
   错了，后者是调用方没声明；两者的修复动作不同，混在一起会让诊断变难。
5. **预算顺序 `Rows → DigestBytes → Work → Entries`**：先查最能提前否定的、最便
   宜的；顺序固定才能让「同一份输入在最紧的 scope 上先报错」成为可断言行为。

## 11. 可执行证据

`pkg/prism_scene/text/unit/row_diff.rs`，12 项：

- 单行变化：`a_single_changed_row_is_the_only_row_marked_dirty`（`unchanged ==
  [0,2,3]`、`changed == [1]`、`dirty_rows()` 精确、并集 ⊂ 整组 4 行）。
- 多组多行稀疏：`sparse_changes_across_several_groups_are_exact`（两个组、两个不
  同数量的脏行、`counts().unchanged == 5`）；`a_group_only_the_previous_revision_has_is_reported_as_removed`（删除组只进 `removed`，`needs_rewrite() == false`）。
- 回退：`a_row_count_change_falls_back_to_the_whole_group`、
  `missing_or_unusable_row_width_falls_back_and_counts`（缺失/零宽/不对齐三种，各
  自计数）、`irregular_columns_and_row_sets_fall_back_and_counts_add_up`（列数不
  符 / 字节不整行 / locals 集合变 / 配对歧义两组计数 == 2）。
- 摘要：`the_row_digest_separates_distinct_rows_and_a_bad_digest_is_caught`（内容、
  位置、长度都影响摘要；并有常量摘要的反例证明「误判未变化」这一失败方向会被抓到）。
- 预算：`every_budget_scope_rejects_one_unit_short_without_a_partial_result`（四项
  各减一被拒、错误字段精确、`limit == used` 接受）；
  `a_rejected_diff_prices_the_same_with_and_without_a_budget`（拒绝时报的价与成功
  时收的价一致，因为定价遍没哈希）。
- 确定性：`the_diff_is_bit_identical_across_runs_and_input_orders`（两遍、组顺序反
  转、行顺序反转，三次 `assert_eq!`）。
- 联动：`row_level_writes_reach_the_same_world_as_a_whole_group_rebuild`（写 1 行
  与写 4 行到达同一世界，且与全新物化逐位相同）、
  `a_plan_without_a_row_abi_keeps_the_coarse_answer_and_a_tight_budget_refuses`
  （不给行宽则 `row_diff() == None`；计划级预算超限映射到
  `ReloadRejectReason::RowBudget` 且 `instance == 0`）。

测试基线：244 passed + 1 ignored + 1 doctest → **256 passed + 1 ignored + 1
doctest**（+12，既有测试一行未改）。`cargo fmt -p prism_scene -- --check` 干净；
`cargo clippy -p prism_scene --features materialize --all-targets --no-deps
--offline -- -D warnings` 在本 crate 零告警（唯一告警是既有的 `prism_ecs`
`apply_from_reflect` 未使用，`pkg/prism_ecs/src/reflect_bridge.rs:124`，未修）。
