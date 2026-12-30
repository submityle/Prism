# prism_scene 模块设计（中文）

本文是 `pkg/prism_scene` 的**模块级**设计补充，只覆盖仓库根
`docs/prism_scene_design_zh.md` 尚未展开到「接口与不变量」层面的部分：起
`v0.11.0` 的**模板热重载**（系统设计 §13「热重载与 override 保全传播」的落地
形态）。

系统级语义（模板/实例/嵌套/驻留的整体模型）仍以仓库根设计文档为准；本文不复制
它，只补齐三件事：三段式边界、三类分类判据的**唯一出处**、以及「失败零改动」的
证明链与不可达错误臂。

---

## 1. 模板热重载（`template_hot_reload`，v0.11.0）

模块入口在 `pkg/prism_scene/src/template_hot_reload.rs`，`#[cfg(feature =
"materialize")]`。它**不**新增世界写入原语，也**不**新增第二套分类规则：一类
判定全部委托给 `entity_update`，本模块只负责「哪个实例得到哪种答案」以及「一次
重载跨多个实例的事务性」。

### 1.1 三段：版本 / 计划 / 应用

三段严格不重叠，且每一段都可以单独作为公开入口使用。

| 段 | 入口 | 是否读世界 | 是否写世界 | 失败时的世界 |
|---|---|---|---|---|
| 版本 | `TemplateVersion::of` / `relate` | 否（只读视图字节） | 否 | 不变 |
| 计划 | `plan_hot_reload` | 只读（`&World`） | 否 | 不变 |
| 应用 | `prepare_hot_reload`（预演）+ `apply_prepared_hot_reload`（落地） | 读 | 预演不写，落地全写 | 不变（见 §1.6） |

一条龙封装是 `reload_template`；它与手动三段**完全等价**，只是把
`ReloadReject`（计划阶段拒绝）也归一到 `ReloadFailure` 的
`ReloadFailureKind::Rejected` 里，好让上层只处理一种失败类型。

#### 1.1.1 版本：内容寻址的修订关系

`TemplateVersion` 是对**完整内容**的 `u64` 摘要（FNV-1a 64），覆盖：wire
version、模板 `guid`、`schema`、plan 结构（每组的 archetype signature、组内
locals、列字节、entity-valued 字段槽、hierarchy、`reserved_local_base`）、名字
表、嵌套槽、驻留提示、依赖表。

- 顺序无关性：hierarchy 对、名字、嵌套槽、驻留提示、依赖表、entity-valued 字段
  槽都按「逐元素子摘要排序后折叠」的方式参与哈希，因此同内容不同书写顺序得到同一
  摘要。**组顺序例外**——`FieldSlot` 用组下标索引它，顺序有语义，按声明顺序哈希。
- 确定性：纯字节函数，不用 `DefaultHasher`、不用地址、不用时钟、不用指针身份。
  同一份字节在任何平台、任何一次运行都得到同一个数。测试
  `template_version_is_deterministic_and_content_addressed` 用「同字节两遍相等 /
  改 `with_tier` 或 `entity_count` 后不等」直接钉住这一点。

`VersionRelation` 只有三态，正是热重载需要的全部：

- `Unchanged` —— 内容一致，无需任何写入；
- `ContentChanged` —— **同一** `guid` 的新内容，可以做重载；
- `DifferentTemplate` —— `guid` 不同。这不是重载，计划阶段直接
  `ReloadRejectReason::DifferentTemplate` 拒绝。

之所以强调「同一 guid」，是因为 `stage_nested_replacement` 只接受同 guid 的替换
（`NestedInstantiateError::TemplateIdentityMismatch` 是另一条路径的错误臂）。把
它提前到计划阶段，可以让应用阶段的两条身份错误臂变成**不可达**。

#### 1.1.2 计划：只读、自足、可预演

`plan_hot_reload(&World, &[SceneTreeSpawn], &ReloadRequest) -> Result<ReloadPlan,
ReloadReject>` 做的事，按顺序：

1. `relate` 两个版本，`DifferentTemplate` 立即拒绝；
2. 校验两个视图（`validate_view`）与两份 schema（`validate_schema`）：schema 里
   的 local 必须属于对应修订的模板（`SchemaLocalNotInTemplate`）；
3. 求结构差异 `StructureDelta`（见 §1.4）；
4. 逐实例：根必须存在（`MissingInstanceRoot`）、实例当前的 `SceneInstance.template`
   必须等于旧修订（`NotOfTemplate`）、逐 local 求组件差、定价、按预算校验
   （`check_budget`，顺序 Instances → Slots → Work）；
5. 产出 `ReloadPlan`（携带 `version`、两个 guid、`limits`、逐实例
   `ReloadInstancePlan`、总 `cost`）。

**自足性**：`ReloadPlan` 不借用两个 `TemplateView`。`prepare_hot_reload` 与
`apply_prepared_hot_reload` 只吃 `&ReloadPlan` + 世界 + 值源 + provider，所以
「今天算出的计划明天落地」仍然表示同一件事，且计划可以存储、打日志、比对（`Eq`）
——这也让确定性测试可以逐字段比较两遍计划。

**预演**：`ReloadInstancePlan` 逐实例给出 `class`、目标 `template`、`nested` 槽与
逐 local 的 `PlannedLocal{previous, target, added, removed}`。调用方据此可以在
写入前回答「哪些实体会被迁移、哪些会重建、每个 local 会增删哪些组件」。

#### 1.1.3 应用：先证明、后写

`prepare_hot_reload(&mut World, Vec<SceneTreeSpawn>, &ReloadPlan, &V, &P)`：

- `V: ReloadValues` 提供**值来源**：`writes(&World, Entity, LocalEntityId,
  &LocalDelta) -> Result<Vec<ComponentWrite>, MigrateError>`。所有
  `ComponentWrite` 在**这一阶段**就构造完毕，然后 `move` 进
  `SlotUpdate::new(layout, move |_, _| Ok(writes))`。这样做的原因是
  `SlotUpdate::new` 要求 `FnOnce + 'static`，而值源要读 `&World`；先把写入算好
  再移交，既满足 `'static`，又把「值源可能失败」全部留在写入之前。
- 每个非重建实例被翻译成一个 `UpdateCandidate::update(路径 = Vec::new(),
  TypedUpdate, nested = 新视图的嵌套槽 locals)`；重建实例翻译成
  `UpdateCandidate::rebuild(Vec::new(), plan.next)`。整棵树的候选交给
  `prepare_scene_tree`，由它完成**全部**活体判定（布局、pairs、所需组件集、
  archetype 归属）。
- 重建实例在这一阶段被 `stage_nested_replacement` 预置出**新代**，旧代仍权威；
  `PreparedReload` 被 `#[must_use]` 标注，`discard(&mut World)` 能把每一代的旧树
  原样取回。

`apply_prepared_hot_reload(&mut World, PreparedReload)` 只做一件事：对整批调用
`apply_prepared_scene_tree`，然后把 `EntityUpdateReport` 翻译成带逐实例/逐 local
身份的 `ReloadReport`（旧 `Entity` → 新 `Entity` 或保持、`in_place_slots` /
`migrated_slots`、三类计数）。

### 1.2 分类判据（唯一出处）

`StructureDelta::between(prev, next)` 只看**形状**，任一不同即视为结构变化：

- locals 集合（`plan.entity_count` 内的 local 顺序无关集合）；
- hierarchy 边集合（排序去重后逐对比较）；
- 嵌套槽的 `root` 集合。

逐 local 的组件差 `component_delta(live, previous_schema, next_schema)` 在
`ComponentId` 空间做纯集合算术：

```
removed  = live ∩ previous_schema − next_schema
target   = (live − removed) ∪ (next_schema − live)
added    = next_schema − live
```

`removed` 被 previous_schema **夹住**，所以重载永远不会摘掉模板从未声明过的组件。
判定表：

| 情形 | class | 判据 |
|---|---|---|
| 形状不变、且所有 local 的 `target == live` 且 `added`/`removed` 皆空 | `InPlace` | 声明的布局就是活的布局 |
| 形状不变、但某 local 需要增删组件（`ComponentChangePolicy::Migrate`，默认） | `Migrated` | 同一 `Entity`，布局重组 |
| 形状不变、但调用方要求 `ComponentChangePolicy::Rebuild` | `Rebuilt` | 纯粹的策略选择：宁可重建也不迁移 |
| 形状变化（locals / hierarchy / 嵌套槽） | `Rebuilt` | 实例整体重新生成 |

`Rebuilt` 的 `PlannedLocal` 不做组件差分（`previous`/`added`/`removed` 留空、
`target = next_schema.components(local)`）：重建后的内容由新模板与值源决定，
差分没有语义。

**复用点**（不复制第二套判定）：

1. 活实例的布局真相来自 `entity_update::live_layout`（活组件集 + 活 `pairs`，
   含 `ChildOf` 关系对），本模块只用它把 `pairs` 透传给 `SlotLayout`；
2. 逐槽的「声明集 vs 活集」判定、`InPlace`/`Migrated` 区分、`rewritten` 计数、
   `LayoutNotProduced`/`LayoutNotApplied`/`ArchetypeMoved` 等全部由
   `entity_update::prepare_scene_tree` 与 `apply_prepared_scene_tree` 产生；
3. 重建的 stage/commit/discard、实例计数、泄漏计数复用 `nested_runtime`；
4. 深拷贝式的整体差异算法（`reload::diff_templates`）**未**复用：它工作在 owned
   `SceneTemplate` 上并要求持久化快照，而热重载的输入是两份借用视图 + 活世界，
   语义入口不同。两者的关系是互补的：`reload` 面向「持久化快照迁移」，本模块面向
   「存活实例的活体重载」，活体判定 100% 委托 `entity_update`。

### 1.3 失败零改动

`World` 不可 clone，因此没有回滚路径，也不需要：所有可拒绝的判断都在写入之前。

**证明链（逐条对应一个可执行断言）**：

1. **计划阶段拒绝**：`plan_hot_reload` 只取 `&World`，签名上不可能写。测试
   `budget_bounds_fail_closed_without_touching_the_world` 对三个预算各减一后断言
   `capture(world, tree)` 与拒绝前**逐位相等**（`entity_count`、`NestedStageLeaks`
   、逐 local 的 `(Entity, Marker, Health)` 全等）。
2. **值源失败**：`ReloadValues::writes` 的错误在 `prepare_hot_reload` 里被转成
   `ReloadFailureKind::Refused(EntityUpdateError::MigrationFailed{local, code})`，
   此时尚未提交任何 `UpdateRequest`。测试
   `value_source_failure_leaves_the_world_identical` 断言世界逐位不变。
3. **必需组件闭包越界**：见 §1.4，prepare 阶段就拒绝，世界逐位不变（测试
   `required_component_pull_in_is_refused_before_writing`）。
4. **构造器失败**：第二个实例的 `provider.typed_plan` 返回 `Unavailable` 时，第一个
   实例的 stage 已经存在。`assemble_failure` 会先 `PreparedSceneTree::discard`
   把已备的旧代原样取回，再按**调用方顺序**把「已备旧树 + 失败者旧树 + 剩余旧树」
   拼回，因此 `failure.trees` 与入参一一对应。测试
   `constructor_failure_leaves_every_instance_untouched` 同时断言：两棵树的
   `capture` 各自不变、`entity_count` 不变、`abandoned_nested_stage_leaks()` 不增长
   （后者正是「stage 被 discard 而不是被 Drop 泄漏」的证据）。

**不可达错误臂（文档化，而不是假装不存在）**：

- `ReloadFailureKind::Invariant(EntityUpdateError)` —— `apply_prepared_scene_tree`
  的唯一失败臂。它只在「prepare 与 apply 之间活的列集发生了变化」时出现
  （`EntityUpdateError::ArchetypeMoved` 的更一般形式），而本模块在两段之间不执行
  任何别的写入，且 §1.4 的闭包检查把「写入拉入未声明组件」也堵在 prepare 里。上层
  若在两段之间插入对同一批实体的其它写，这个臂就会变得可达——这是文档里的
  契约，不是假设。
- `NestedInstantiateError::TemplateIdentityMismatch` —— 同 guid 替换不会产生；
  `DifferentTemplate` 在计划阶段已被拒。
- `ReloadRejectReason::InstanceCountMismatch` —— 只在调用方把 `prepare_hot_reload`
  的 trees 与计划错配时可达（防御性检查，正常三段串联不可达）。
- `ReloadRejectReason::MissingLiveLocal` —— 只在非重建类别可达；重建类别不要求新
  local 现在存在（`structural_change_rebuilds_the_instance` 与
  `constructor_failure_leaves_every_instance_untouched` 分别是它的两个方向）。

### 1.4 必需组件闭包守卫

`ComponentWrite::insert::<C>` 的写入会让 ECS 按 `C` 的 required 闭包**顺带插入**
未声明的组件，从而使 `apply_slot` 的「写入后重读组件集 != 声明集」检查失败——那是
一个**写入已落地之后**的失败，违反零改动。

因此 `check_writes` 在 prepare 阶段为每个非删除写入求
`required_closure(world, component)`（沿 `ComponentInfo::required()` 传递闭包，
带去重与上限），并要求闭包内每个成员都属于 `previous ∪ 非删除写入`，否则拒绝为
`ReloadRejectReason::RequiredComponents{local, component, missing}`。这样 apply 阶段
的 `LayoutNotApplied` 变为不可达；测试用 `Loud`（requires `Quiet`）声明一个未在
schema 与模板里出现的组件，把这条守卫钉住。

### 1.5 预算（fail-closed）

`ReloadBudget{max_instances, max_slots, max_work}`（默认 `1024 / 65536 /
262144`），`ReloadCost{instances, slots, work}` 的定义：

- `instances`：`SceneTreeSpawn::instance_count()`（含嵌套子树，即真正会被重建/迁移
  的实例总数）；
- `slots`：每个非重建实例的 local 数；重建实例记 0（它没有逐槽迁移）；
- `work`：非重建实例记 local 数，重建实例记 `instance_count + local 数`（一次
  spawn 加上逐 local 的声明求值）。

`check_budget` 在**每个实例之后**立即比较，`used > limit` 即拒
（`ReloadRejectReason::Budget{scope, limit, required}`）。超限是**全批**拒绝，
不产生部分计划、不写世界；`== limit` 接受。测试对三项各减一验证拒绝，并用
`ReloadBudget::new(1, 2, 2)` 验证「恰好等于成本」被接受。

### 1.6 确定性

- 计划不含 `Entity`，逐实例 `ReloadInstancePlan` 派生 `Eq`，同输入两遍**逐字段
  相等**（`reload_is_deterministic_and_batch_order_independent`）。
- 两个同构世界得到相等的计划；报告用「丢 `Entity` 的 shape」
  `(class, local 数, identity_preserved)` 比较，相等。
- 批次顺序无关：分类只依赖实例自身的活集与声明集，因此把批次反序后，计划的逐实例
  序列恰好是原计划的反序（测试直接断言 `reversed_instances == plan.instances()`）。
- 组件差、结构差、闭包遍历、摘要折叠全部用排序后的集合，不依赖 `HashMap` 迭代序
  或插入序。

### 1.7 可观测

`ReloadReport` 给三类计数（`in_place` / `migrated` / `rebuilt`，另有
`counted(class)`），逐实例 `ReloadInstanceDetail{class, planned, template,
previous_root, current_root, locals, in_place_slots, migrated_slots}`，逐 local
`ReloadLocalDetail{local, previous, current, preserved}`，以及身份查询
`identity_preserved()`（实例级与报告级）与 `preserved_locals()`。被拒原因统一在
`ReloadRejectReason`，失败统一在 `ReloadFailure{instance, kind, trees}`——
`trees` 始终按调用方顺序归还，失败后调用方可以直接继续用旧代。

### 1.8 组件集为何由调用方声明（`ReloadSchema`）

模板列的 archetype signature 用 `ComponentTypeId`（类型名哈希），活体 archetype
用 `ComponentId`；两者只通过反射桥接，而本 crate 默认不启用反射。更硬的约束是：
typed spawner 拒绝任何带列载荷的 plan（`InstantiateError::TypedSpawnRequired`），
而 `columns.len() == signature.len()`，所以**内容在 typed 组件里的模板，其
signature 必然为空**——组件集无法从视图推出来。

`ReloadSchema` 就是调用方对某一修订版的声明：「这个模板的 local N 上有哪些
`ComponentId`」。它同时给了零改动的一个额外保证：删除被 `previous_schema` 夹住
（见 §1.2），重载永远摘不掉模板从未拥有的组件。

### 1.9 未覆盖边界

- 嵌套子实例不递归重载：只有该节点整体 `Rebuilt` 时其子槽才随之 restage；子模板
  自身的重载是「对子视图的第二次计划」。
- 组件**值**的迁移策略在调用方（`ReloadValues`）。本模块只保证「要么全写、要么
  不写」，不规定旧值如何映射到新 schema。
- 实例的 override / 持久化身份保全沿用 `nested_runtime` 的既有语义（同 guid 替换
  会走 `replay_instance_overrides`），本模块不额外处理。

### 1.10 可执行证据

`pkg/prism_scene/text/unit/template_hot_reload.rs`（12 个测试，全部真实执行）：

| 测试 | 钉住的不变量 |
|---|---|
| `template_version_is_deterministic_and_content_addressed` | 摘要的确定性与内容敏感性；`relate` 三态 |
| `different_template_identity_is_refused` | `DifferentTemplate` 拒绝且世界不变 |
| `in_place_reload_preserves_entity_identity` | `InPlace`：`entity_count` 不变、旧 `Entity` 仍可取组件、`migrated_slots == 0` |
| `component_set_change_migrates_and_keeps_entities` | `Migrated`：`added`/`removed` 精确、同一 `Entity`、`migrated_slots == 2` |
| `structural_change_rebuilds_the_instance` | `Rebuilt`：旧实体回收、`entity_count == 3`、`slot_count == 0`、`cost.work == instance_count + locals` |
| `component_change_policy_can_rebuild_instead_of_migrate` | 策略开关让纯组件变化走重建 |
| `budget_bounds_fail_closed_without_touching_the_world` | 三项预算各减一被拒 + 逐位不变；恰好等于成本被接受 |
| `required_component_pull_in_is_refused_before_writing` | 闭包守卫在写入前拒绝 |
| `value_source_failure_leaves_the_world_identical` | 值源失败 → `Refused(MigrationFailed)` + 逐位不变 |
| `constructor_failure_leaves_every_instance_untouched` | 第二个实例构造失败 → 两棵树按序归还、逐位不变、泄漏不增长 |
| `one_call_reload_reports_three_classes` | `reload_template` 一条龙与三类计数 |
| `reload_is_deterministic_and_batch_order_independent` | 两遍计划相等、跨世界相等、批次反序后逐实例反转相等 |

「逐位不变」的判据是 `WorldState{entities, leaks, locals}`：`entity_count`、
`abandoned_nested_stage_leaks()`、以及按 local 排序的 `(LocalEntityId, Entity,
Marker, Health)` 四元组。
