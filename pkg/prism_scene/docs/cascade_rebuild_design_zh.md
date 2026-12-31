# prism_scene 模块设计（中文）

本文是 `pkg/prism_scene` 的**模块级**设计补充，只覆盖仓库根
`docs/prism_scene_design_zh.md` 尚未展开到「接口与不变量」层面的部分：起
`v0.14.0` 的**级联重建**（一次嵌套模板变更 → 一条确定事务链）。

系统级语义（模板/实例/嵌套/驻留的整体模型）仍以仓库根设计文档为准；本文只补齐四
件事：受影响树的集合**怎么求出来**、提交顺序为什么是唯一的、为什么重建结果**逐位
等于从零实例化**、以及「要么全成要么零改动」在实现上靠什么保证。

---

## 1. 级联重建（`cascade_rebuild`，v0.14.0）

模块入口在 `pkg/prism_scene/src/cascade_rebuild.rs`，`#[cfg(feature =
"materialize")]`。它**不**新增世界写入原语：staging 与唯一的退役点仍然在
`nested_runtime::NestedTreeStage`，解析仍然在 `nested_cascade::NestedResolver`。本
模块只做三件事：算闭包、定顺序、把整批折成一次 stage + 一次 commit。

三个入口（`P: NestedSceneProvider`）：

```rust
pub fn plan_cascade_rebuild(
    world: &World,
    trees: &[SceneTreeSpawn],
    changed: &[StableGuid],
    provider: &P,
    budget: CascadeBudget,
    limits: NestedSpawnLimits,
) -> Result<CascadePlan, CascadeCause>;

pub fn apply_cascade_rebuild(
    world: &mut World,
    trees: Vec<SceneTreeSpawn>,
    plan: &CascadePlan,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<CascadeOutcome, CascadeFailure>;

pub fn cascade_rebuild(/* 上面两个的合并 */) -> Result<CascadeOutcome, CascadeFailure>;
```

`plan` 只读 `&World`、零写入、可预演；`apply` 是唯一写世界的入口，且只接受一份
已经算好的 `CascadePlan`（计划与批次之间的绑定在写入前校验，见 §1.5）。

### 1.1 契约前提

| 前提 | 结论 |
|---|---|
| `World` 不可 `Clone`，没有整世界快照 | 「零改动」不能靠回滚快照，只能靠**不做破坏性写入**：stage 只增、commit 才退役旧代 |
| 既有范式：`&World` 上校验，单点不可失败提交 | 本模块照抄：plan（零写）→ 预算（零写）→ 全部 stage（只增）→ 全部 commit |
| `#![forbid(unsafe_code)]`、`no_std + alloc` | 只用 `alloc` / `core` 集合，`BTreeMap` / `BTreeSet` 而非 `HashMap`（迭代序即排序序，可复现） |
| 嵌套依赖只有一条真相：descriptor 的 `NestedSlot` 图 | 依赖闭包从 `ResolvedTemplate` 递归读，**不**扫组件、不靠命名/路径匹配 |
| 实例身份的唯一凭证是 `SceneInstance` 锚点 | 每棵树是否存活、其根模板是什么，都从根实体的 `SceneInstance` 读 |

### 1.2 依赖闭包怎么求

输入是**批次内**的 `&[SceneTreeSpawn]` 与**变更集** `&[StableGuid]`。对每棵树：

1. 取根实体的 `SceneInstance`，读出 `instance.template`；根实体不存在 / 没有锚点
   ⇒ 该句柄已失效，跳过（不报错，由调用方决定要不要回收）。
2. `NestedResolver::new(provider, limits).resolve(template)` 一次性把整棵子树解析成
   `ResolvedTemplate`（含 `children: Box<[ResolvedChild]>` 与 `instance_cost`）。解析
   在同一批次内**跨树复用**缓存，所以三棵共享 `1 → 2 → 3` 链的树只付一遍解析。
3. 在 `ResolvedTemplate` 上递归求「根到最近变更模板的跳数」：

```rust
fn changed_depth(resolved, changed, depth) -> Option<usize> {
    if changed.contains(&resolved.guid()) { return Some(depth); }
    resolved.nested().iter()
        .filter_map(|child| changed_depth(child.resolved(), changed, depth + 1))
        .min()                      // 多个变更模板时取最近的那个
}
```

`None` ⇒ 该树与变更集**无依赖关系**，不进批次。`Some(d)` ⇒ 进批次，`dependency_depth
= d`。这一步就是「直接或间接引用」的判定：直接引用是 `d == 0`，间接引用是 `d > 0`，
判定只看 descriptor 图，与树的大小、驻留层、是否被裁剪都无关。

### 1.3 顺序：为什么是唯一的

排序键是二元组 `(dependency_depth, CascadeKey)`，其中 `CascadeKey = (template,
ordinal)`，`ordinal` 是该树在调用方切片里的下标。

- **深度升序**：叶子最近的先重建。深层树的重建只依赖 descriptor（一次
  `resolve` 的纯函数结果），不依赖浅层树刚重建出来的实体，所以深度序不是「数据依赖
  倒逼」，而是**为了让顺序由内容唯一决定**：任何依赖 descriptor 的排序只要把深度当
  第一键，就与哈希种子、分配地址、遍历顺序全部无关。
- **同深度按 key 升序**：`template` 是内容标识，`ordinal` 是调用方给的位置。同一模板
  的多棵同深度树之间没有任何语义差别，用 `ordinal` 破平局使排序成为**全序**（不存在
  「两个元素比较相等」的并列，因此 `sort_by` 的输出与输入顺序无关，也与排序算法的稳
  定性无关）。

`CascadePlan::commit_order()` 就是这条全序的投影，`apply` 严格按它 stage、按它
commit；`CascadeReport::commit_order()` 回放同一序列，测试用它做逐项断言。

### 1.4 「重建后 == 从零实例化」的论证

命题：设 provider 对每个模板给出的 `typed_plan` 与 `replay_instance_overrides` 都是
**纯函数**（同样输入同样输出、不依赖世界历史），则一次 `cascade_rebuild` 之后的世界，
在「实例集合、组件位、层级边」三个层面与「在一个空世界里用同一 provider 把同样的三
个根模板 `spawn_nested_typed` 一遍」逐位相同。

论证按写入点分三段：

1. **新代怎么造**：每个实例走的是
   `spawn_typed_plan(world, &template.plan, provider.typed_plan(guid))` —— 与
   `nested_runtime::stage_nested_tree` 完全同一个调用；实例内层级由
   `spawn_locals_core` 物化成 `ChildOf`，嵌套层级由 `attach_instance` + 显式
   `add_relation::<ChildOf>(child_root, parent)` 连边。这两步都不读旧代的任何实体，
   只读 descriptor 与 provider ⇒ 新代的每个字节都是从零 spawn 的函数。
2. **旧代怎么退**：`NestedTreeStage::commit` 先 `previous.despawn_tree(world)` 再返回
   staged。退役发生在**新代已经完整造好之后**，且退役范围恰好是「这棵树原来的整棵
   子树」，不含别的东西 ⇒ 净效果是「删旧加新」而不是「改旧」。
3. **叠加**：整批按 §1.3 的顺序逐棵树做上面两步，各棵树的实体集合互不相交（树由根
   句柄唯一确定，嵌套子树的根只属于其父树），所以叠加没有覆盖/悬挂边。

因此唯一可能偏离「从零」的来源是 **provider 的历史依赖**：如果
`replay_instance_overrides` 把旧实例里的东西搬进新实例（它正是为此存在的），重建结果
就**有意**带上了这份历史，此时等式改写为「等于从零 + replay 的结果」。测试
`rebuilt_world_equals_from_scratch_instantiation` 用 no-op replay 把这句话钉成可执行
证据：`canonical` 逐位比较（实例序、`Marker` 的 `to_bits`、`ChildOf` 父子局部索引、
`persistent` / `tier` / override 计数），并与空世界的从零 spawn 相比。

### 1.5 单点提交：不许边 stage 边 commit

`apply_cascade_rebuild` 的形状是两段循环，中间没有任何写入旧代的操作：

```text
for target in plan.targets():                     // 第一段：只 stage
    typed = provider.typed_plan(target.key.template)?
    staged.push(NestedTreeStage::new(stage_node(...), Some(previous_handle)))
for (index, stage, detail) in staged:             // 第二段：只 commit
    trees[index] = stage.commit(world)
```

- 第一段里 `stage_node` 只调用 `spawn_typed_plan` + `attach_instance` + `add_relation`，
  全是**加法**；旧树一个实体都没动，所以中途失败时旧世界仍然完整、句柄仍然有效。
- 第二段的 `commit` 不可失败（`NestedTreeStage::commit` 的契约），因此「commit 到一半
  失败」这个状态不存在。
- 失败只有两条路径，都在 `CascadeFailure { cause, trees }` 里把批次原样交还：
  - **写入前**（`cause.is_before_write() == true`）：`Budget` / `Rejected` / `StalePlan`
    —— 一次 stage 都没做，`world` 一个字节没变。
  - **写入中**（`Aborted`）：至少一个候选已经 staged，`abort()` 逆序 `discard` 它们，
    旧树全部仍 live，`world` 仍是一个字节没变。
- 两条路径都不泄漏 staged 代：每个 `NestedTreeStage` 一定被 `commit` 或 `discard`
  消费一次，所以 `abandoned_nested_stage_leaks()` 持平（`NestedTreeStage` 的
  `#[must_use]` + 泄漏守卫是这件事的兜底，不是它的实现）。

计划与批次的绑定也在这里校验：`check_plan_fits` 逐 target 读 live
`SceneInstance.template`，与 `plan.key().template()` 不一致即 `StalePlan { index,
cause: IdentityMismatch { planned, live } }`。防止「plan 是按旧批次算的，apply 时传了
另一批」这种最常见的误用。

### 1.6 五项预算（fail-closed，任何写入之前）

| 作用域 | 计费口径 | `limit()` |
|---|---|---|
| `Depth` | 批次内 `dependency_depth` 的最大值（只有一棵树时是它自己的深度） | `max_depth` |
| `Trees` | 受影响的树数（`targets.len()`） | `max_trees` |
| `Instances` | `Σ resolved.instance_cost()`，即整批将被重建的实例总数（含嵌套子树） | `max_instances` |
| `VariantEntries` | `Σ live_variant_entries(tree)`，即受影响的活树上**已经存在的** override 条目总数（property + structural，递归含嵌套子树；`saturating_add` 累加） | `max_variant_entries` |
| `Work` | `Σ closure_work(resolved)`，`closure_work = entity_count + 1 + Σ closure_work(child)` —— 一个 work 单位 = 一个实例要写的局部实体行（+1 记该实例自身的锚点写） | `max_work` |

- `VariantEntries` 是 v0.19.0 新增的维度：逐字段保留意味着每个被重建的实例都可能搬运
  一批条目，而「搬多少条」不体现在 `Instances` / `Work` 里。它按**旧活树**计价而不是
  按保留结果计价 —— 旧树上的条目数是保留数的上界（保留只会丢、不会造），因此「先计
  价、再 stage」仍然成立，且计价本身是纯读（零写）。
- 检查顺序固定为 `Depth → Trees → Instances → VariantEntries → Work`，第一个超限的作
  用域即拒绝，因此
  同一份计划对同一份超限预算给出**稳定**的拒绝原因（不随字段顺序变化）。
- 五项都在 `plan_cascade_rebuild` 内、**任何 stage 之前**检查；`CascadeBudgetReject
  { scope, limit, used }` 三个只读字段给出可诊断的账面，`CascadeCause::is_before_write()`
  为 `true`。
- 默认值 `CascadeBudget::default() = { max_depth: 64, max_trees: 256, max_instances:
  4096, max_variant_entries: 65536, max_work: 65536 }`，与
  `NestedSpawnLimits::default()`（`{64, 4096}`）同级，但语义不同：后者是**单棵树**的
  解析/生成限制，前者是**整批**的级联限制。`CascadeBudget::new(max_depth, max_trees,
  max_instances, max_work)` 保持四参构造（新维度取默认值），要收紧新维度用
  `with_max_variant_entries(limit)` builder。

### 1.7 三类错误的世界语义

| 失败 | 什么时候发生 | 变体 | 世界 |
|---|---|---|---|
| 嵌套环 | `plan` 的 `resolve` 检测到 `active` 栈中重复 guid | `Rejected(NestedInstantiateError::Cycle(guid))` | 不变（plan 零写） |
| 模板缺失 | `resolve` 在 provider 取不到某个被引用的 descriptor | `Rejected(...::MissingTemplate(guid))` | 不变 |
| provider 失败 | ① `resolve` 期间取 plan / ② `typed_plan` 取根计划 / ③ `replay_instance_overrides` | `Rejected(..::Provider(e))` 或 `Aborted(..::Provider(e))` | 不变（stage 只增，已 staged 的被 `discard`） |

判据是「第一个候选是否已经 staged」：`staged_count == 0` ⇒ `Rejected`（一次写入都没
发生），否则 ⇒ `Aborted`（有候选被造出来、又被完整撤掉）。两者对调用方的**世界保
证**相同，区别只在诊断（`Aborted` 说明「级联已经开始，之后才失败」）。

### 1.8 变体刷新：逐字段保留 + 可校验的账面

重建不保留实体身份（重建 = respawn），但保留**仍然有意义**的实例状态：

| 字段 | 规则 |
|---|---|
| `persistent: Option<PersistentId>` | 无条件搬运（跨重建的稳定标识，正是为了这种场合存在） |
| `tier: ResidencyTier` | 无条件搬运（驻留层是调度决定，与模板形状无关） |
| `overrides: Option<Box<OverrideSet>>` | **逐字段保留**：经 `retain_override_set_with(.., RetentionScope::TargetOnly)` 过滤，能映射的条目原样搬运，映射不了的按条丢弃 |

旧口径（v0.14.0–v0.18.0）是「`validate_for_plan` 失败就整组丢弃」，理由是「一份 over-
ride 集合是针对一份 plan 创作的，静默保留子集等于改变创作语义」。v0.19.0 推翻这条理由：
逐字段保留**不是静默**的，它把「保留了几条、丢了几条、为什么丢」全部写进
`VariantDisposition` 与报告，调用方能逐条复核；相反，整组丢弃会让「模板加了一个槽位」
这种常见改动把用户调过的全部参数清零，损失远大于收益。

#### 保留口径：地址级（`RetentionScope::TargetOnly`）

级联重建手上只有 `InstantiationPlan`，而 `InstantiationPlan` **不携带行宽/对齐 ABI**
（`OverridePlan::from_plan` 因此不派生 `layouts`，见 `prefab_override_design_zh.md` §5）。
所以本切片能证明的只有「目标局部实体还在不在」：

- 目标 local 仍是新 plan 的合法目标（base local 或声明过的 `StructuralOp::AddEntity`）
  ⇒ 保留该条；
- 目标消失 ⇒ 丢弃该条，原因 `DropReason::UnknownTarget`；
- 组件/行宽/对齐级的原因（`UnknownComponent` / `FieldOutOfBounds` / `UnalignedField` /
  `ValidatorRejected`）需要真实 ABI，属于字节层 `retain_across_plans` 的职责，级联路径
  不会产生 —— `VariantDisposition::drops` 仍按 `DropReason::COUNT` 留满五格，因此将来
  接入 `FieldMetadata` 时账面不用改。

#### 账面：守恒式与聚合

对每个变体（`VariantDisposition`）：

```
retained_properties + retained_structural + dropped_properties + dropped_structural
    == candidates
```

其中 `candidates` 是重建前该实例 `OverrideSet` 的条目总数，前两项与后两项分别由
`retain_override_set_with` 的「保留集合」与「丢弃列表」独立统计（`DroppedOverride::kind()`），
所以 `is_balanced()` 不是同一个数的变形，而是两条独立路径的交叉校验。聚合到
`CascadeReport`：`candidates()` / `retained()` / `retained_properties()` /
`retained_structural()` / `dropped()` / `dropped_by(reason)` / `accounting_balanced()`。
注意 `dropped_variants()` 数的是**丢了至少一条的实例数**，与 `dropped()`（条目数）不是
同一单位，函数名与文档都显式区分。

#### 保留结果的三种落法

| 结果 | `new_instance.overrides` | `RebuildReason` |
|---|---|---|
| 一条都没丢（`is_fully_preserved()`，含「本来就没有 override」的空变体） | `old.overrides.clone()`（同样的条目、同样的顺序、同样的值位） | `OwnContentChanged` |
| 部分保留（`is_partially_retained()`） | `Some(Box::new(retention.set().clone()))` | `OwnShapeChanged` |
| 全丢（`is_fully_dropped()`） | `None` | `OwnShapeChanged` |

「一条都没丢」走 clone 而不是「重建一份等价的 set」，是为了让「布局不变」这条最热的路
径保持**逐字节相同**：`OverrideSet` 是插入序 `Vec`，只要经过一次「读出来再写回去」就
可能改变条目顺序，而顺序是编码与指纹的一部分。

`is_preserved()` 的语义因此是「没有丢任何条目」，空变体（`candidates == 0`）也算
preserved —— 这保住了「一个没有 override 的实例不该被算成降级」这条既有断言，也让
`preserved_variants() + dropped_variants() == instance_count()` 继续成立。

#### 已知边界：结构操作只做地址级复检

保留下来的 `StructuralOp` 不再逐条对照新 archetype 复检（例如新基底已经自带该组件时，
保留的 `AddComponent` 会冲突）。这是与旧闸门一致的地址级宽松：`validate_impl` 对属性
override 也从不检查组件是否存在于基底（`OverrideSet` 不携带基底的组件清单），真正能
拒绝这类冲突的是 `FieldMetadata` + `retain_across_plans` 的字节层路径。写进这里是为了
让下一个切片知道缺口在哪，而不是让调用方误以为保留是「全量校验通过」。

### 1.9 与 v0.7.0 `refresh_cascade_tree` 的分工

| | `nested_cascade::refresh_cascade_tree`（v0.7.0） | `cascade_rebuild`（v0.14.0） |
|---|---|---|
| 触发 | 实例**状态**偏离（`variant_targets` 挑出 override/驻留不一致的树） | 模板**内容/形状**变了（`changed: &[StableGuid]`） |
| 集合 | 调用方显式给的 targets | 依赖闭包（按深度自动求，间接引用也算） |
| 顺序 | 调用方顺序 | `(dependency_depth, (template, ordinal))` 全序 |
| 变体 | 全量 replay，不判合法性 | 逐字段保留（地址级 `RetentionScope::TargetOnly`）+ 逐条守恒账面 |
| 共享 | `NestedTreeStage` 先全部 stage 再全部 commit | 同左（复用同一原语，不重写提交点） |

### 1.10 边界与已知未覆盖

- **保留是地址级的**：级联路径只看目标 local 是否还在，行宽/对齐/校验器级的原因不会
  产生（见 §1.8）。`VariantDisposition::drops` 已按 `DropReason::COUNT` 预留格子，接入
  `FieldMetadata` 时只需换 `RetentionScope` 与传入真实 ABI。
- **结构操作不做 archetype 复检**：保留的 `AddComponent` / `AddEntity` 不再对照新基底
  的组件清单校验冲突（旧闸门同样不看），需要字节层路径才能拦住。

- 批次由调用方给：`plan` 不会自己扫 `World` 找「所有活着的树」。理由是世界里没有
  「树」这一级容器（只有 `SceneTreeSpawn` 句柄），扫描会把「哪些树是逻辑上活着的」
  这个决定从运行时挪进本模块。调用方应传运行时维护的活动树列表。
- 单棵树内部若同一个模板在多个槽位出现，会被解析成多个 `ResolvedChild`，`Work` 按
  每个实例分别计费（`resolved.instance_cost` 已按实例计数），不做去重。
- `apply` 之后旧句柄全部失效（根实体已退役），`CascadeOutcome::trees` 是新的句柄；旧
  `Entity` 与被退役的对应关系在 `CascadeInstanceDetail::{previous, rebuilt}` 里。
- 不支持「保留身份的重建」：`entity_update` 的 `Rebuilt` 语义在这里只用于分类，重建
  一律 respawn。若要保身份，路径是 `template_hot_reload` 的 `InPlace` / `Migrated`。
