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

### 1.6 四项预算（fail-closed，任何写入之前）

| 作用域 | 计费口径 | `limit()` |
|---|---|---|
| `Depth` | 批次内 `dependency_depth` 的最大值（只有一棵树时是它自己的深度） | `max_depth` |
| `Trees` | 受影响的树数（`targets.len()`） | `max_trees` |
| `Instances` | `Σ resolved.instance_cost()`，即整批将被重建的实例总数（含嵌套子树） | `max_instances` |
| `Work` | `Σ closure_work(resolved)`，`closure_work = entity_count + 1 + Σ closure_work(child)` —— 一个 work 单位 = 一个实例要写的局部实体行（+1 记该实例自身的锚点写） | `max_work` |

- 检查顺序固定为 `Depth → Trees → Instances → Work`，第一个超限的作用域即拒绝，因此
  同一份计划对同一份超限预算给出**稳定**的拒绝原因（不随字段顺序变化）。
- 四项都在 `plan_cascade_rebuild` 内、**任何 stage 之前**检查；`CascadeBudgetReject
  { scope, limit, used }` 三个只读字段给出可诊断的账面，`CascadeCause::is_before_write()`
  为 `true`。
- 默认值 `CascadeBudget::default() = { max_depth: 64, max_trees: 256, max_instances:
  4096, max_work: 65536 }`，与 `NestedSpawnLimits::default()`（`{64, 4096}`）同级，
  但语义不同：后者是**单棵树**的解析/生成限制，前者是**整批**的级联限制。

### 1.7 三类错误的世界语义

| 失败 | 什么时候发生 | 变体 | 世界 |
|---|---|---|---|
| 嵌套环 | `plan` 的 `resolve` 检测到 `active` 栈中重复 guid | `Rejected(NestedInstantiateError::Cycle(guid))` | 不变（plan 零写） |
| 模板缺失 | `resolve` 在 provider 取不到某个被引用的 descriptor | `Rejected(...::MissingTemplate(guid))` | 不变 |
| provider 失败 | ① `resolve` 期间取 plan / ② `typed_plan` 取根计划 / ③ `replay_instance_overrides` | `Rejected(..::Provider(e))` 或 `Aborted(..::Provider(e))` | 不变（stage 只增，已 staged 的被 `discard`） |

判据是「第一个候选是否已经 staged」：`staged_count == 0` ⇒ `Rejected`（一次写入都没
发生），否则 ⇒ `Aborted`（有候选被造出来、又被完整撤掉）。两者对调用方的**世界保
证**相同，区别只在诊断（`Aborted` 说明「级联已经开始，之后才失败」）。

### 1.8 变体刷新：保留还是显式降级

重建不保留实体身份（重建 = respawn），但保留**仍然有意义**的实例状态：

| 字段 | 规则 |
|---|---|
| `persistent: Option<PersistentId>` | 无条件搬运（跨重建的稳定标识，正是为了这种场合存在） |
| `tier: ResidencyTier` | 无条件搬运（驻留层是调度决定，与模板形状无关） |
| `overrides: Option<Box<OverrideSet>>` | **条件保留**：`set.validate_for_plan(&new_plan).is_ok()` 才搬 |

`validate_for_plan` 会检查每个属性 override 的 `LocalEntityId` 是否仍是新 plan 的合法
目标（base local 或声明过的 `StructuralOp::AddEntity`）。不合法时：

- 整组丢弃（`new_instance.overrides = None`），**不**做子集过滤 —— 一份 override 集合
  是针对一份 plan 创作的，静默保留子集等于改变创作语义；调用方（`edit_history` / 编辑
  器）仍握着原件，可以重新应用或提示用户。
- 记为 `VariantDisposition::Dropped { properties, structural }`，两个计数分别来自
  `OverrideSet::property_count()` / `structural_count()`，聚合进
  `CascadeReport::dropped_variants()` / `dropped_properties()` /
  `dropped_structural()`。
- 该实例的 `RebuildReason` 记为 `OwnShapeChanged`（形状变）而不是
  `OwnContentChanged`（内容变）；后者只用于「变更集包含它、但 override 仍然合法」的
  情形。第三个原因 `NestedDependencyChanged` 给「自己没变、是脚下变了」的实例，所以
  三个原因计数之和恒等于 `instance_count()`。

### 1.9 与 v0.7.0 `refresh_cascade_tree` 的分工

| | `nested_cascade::refresh_cascade_tree`（v0.7.0） | `cascade_rebuild`（v0.14.0） |
|---|---|---|
| 触发 | 实例**状态**偏离（`variant_targets` 挑出 override/驻留不一致的树） | 模板**内容/形状**变了（`changed: &[StableGuid]`） |
| 集合 | 调用方显式给的 targets | 依赖闭包（按深度自动求，间接引用也算） |
| 顺序 | 调用方顺序 | `(dependency_depth, (template, ordinal))` 全序 |
| 变体 | 全量 replay，不判合法性 | 判 `validate_for_plan`，不合法则显式降级 + 计数 |
| 共享 | `NestedTreeStage` 先全部 stage 再全部 commit | 同左（复用同一原语，不重写提交点） |

### 1.10 边界与已知未覆盖

- 批次由调用方给：`plan` 不会自己扫 `World` 找「所有活着的树」。理由是世界里没有
  「树」这一级容器（只有 `SceneTreeSpawn` 句柄），扫描会把「哪些树是逻辑上活着的」
  这个决定从运行时挪进本模块。调用方应传运行时维护的活动树列表。
- 单棵树内部若同一个模板在多个槽位出现，会被解析成多个 `ResolvedChild`，`Work` 按
  每个实例分别计费（`resolved.instance_cost` 已按实例计数），不做去重。
- `apply` 之后旧句柄全部失效（根实体已退役），`CascadeOutcome::trees` 是新的句柄；旧
  `Entity` 与被退役的对应关系在 `CascadeInstanceDetail::{previous, rebuilt}` 里。
- 不支持「保留身份的重建」：`entity_update` 的 `Rebuilt` 语义在这里只用于分类，重建
  一律 respawn。若要保身份，路径是 `template_hot_reload` 的 `InPlace` / `Migrated`。
