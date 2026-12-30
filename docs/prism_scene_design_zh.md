# Prism Scene 顶级次世代 AAA 级场景/预制体系统设计方案

> 面向 Prism（脱离 Bevy 后的独立引擎）的 **场景/预制体模型 + 实体子树模板 + 属性级覆盖（override）+ 嵌套/变体继承 + 数据导向快速实例化 + 常驻档位与按需物化 + 子场景流送 + 热重载 + 确定性回放** 内核设计。它是 `bevy_scene` 的自研替代，是「作者态内容」接入 ECS 的唯一一等模型，也是世界系统的「作者内容砖块」。
> 借形态不抄码。借鉴：
> - **统一场景模型**：Godot（一切皆场景、场景即预制体、场景可嵌套与继承、local-to-scene 资源、`PackedScene` 预打包）
> - **属性级覆盖与嵌套变体**：Unity（Prefab / Prefab Variant / Nested Prefab / modifications 稀疏修改跟踪 / 一键还原与应用回基体 / Prefab Stage）
> - **流送与持久化粒度**：Unreal（World Partition 隐式空间网格 / Level Instance / Packed Level Actor / HLOD 分层代理 / OFPA 每对象文件化协作粒度 / 数据层开关）
> - **数据驱动模板**：Unreal 数据驱动 archetype 与 flecs `IsA` prefab 继承（模板即数据、非脚本类）
> - **数据导向实例化**：数据库列存 SoA（Arrow/Parquet 形态）按 archetype 列块 memcpy、COW 结构共享、mmap 零解析
> - **确定性回放**：事件溯源（Event Sourcing，仅借「delta 可确定性重放」形态，不引入其并发真相源）
> 本文为纯经典数据结构 + 序列化 + 实例化路线，**不含任何 AI/ML 内容**，不含任何 Unreal/Unity 源码或衍生代码。

- 版本： v0.4（设计与实现同步版；`pkg/prism_scene` 已交付事务化实例化、结构与属性 override、typed 嵌套、确定性常驻调度、模板/manifest 编解码、持久化快照与 reload plan。文件 I/O、bake/CAS、世界侧 proxy 执行器和 GPU 后端仍由对应 crate 接管，属于明确的跨 crate 契约而非本 crate 的占位实现。clean-slate 全新 crate，无旧 API 需保留。承接 `prism_ecs`/`prism_asset`/`prism_transform` 已定稿设计，向下复用其身份/存储/依赖/句柄/层级核；向上为重做后的世界系统提供「作者内容单元」契约）
- 适用引擎： Prism（后 Bevy 时代，独立运行时）
- 关键依赖： `prism_ecs`（批量预留/chunk 列写入/`serialize`/`determinism`）、`prism_asset`（`StableGuid`/软引用/依赖闭包就绪/EDL/单文件资产包/热重载 `Modified`）、`prism_transform`（关系驱动层级）、`prism_reflect`（字段路径/override 值序列化/编辑器属性枚举）、`prism_tasks`（并行实例化）、`prism_diagnostic`（计数器/trace）
- 层级定位： 内容层 L5；上接世界系统（流送基座）/渲染/物理/脚本/编辑器，下接 `prism_ecs`/`prism_asset`/`prism_transform`
- 明确约束： 核心 `no_std + alloc`；`std`/`async_io`/`hot_reload`/`editor`/`determinism`/`persist` 为 feature；工作区 `forbid(unsafe_code)`；**不依赖任何 `bevy_*` crate**
- 架构立场： **scene 是单一逻辑真相**（作者编辑的实体内容），世界系统降级为架在其上的「空间流送 + 常驻残留 + 持久化」基座，不另立平行真相源（取代旧 `prism_world_system_design_zh.md` 的 WorldDB-as-truth 定位，该文将按本 crate 契约重写为去 Bevy 多 crate 版本）
- 烘焙归属： 本文所述“烘焙期”产物中，实例化计划 / World Partition Cell / 内容寻址列去重为 `OfflineShipped`，HLOD 簇代理为 `OfflineShipped`（编辑器预览为 `OfflineEditorOnly`），`TransformStatic` 静态变换烘焙为 `OfflineEditorOnly`；离线 DAG、缓存键与 DDC/CAS 归 `Prism Asset Build`（`prism_asset_build_design_zh.md` §2.7/§4.6/§12.8）。逐项契约登记见 `prism_derived_data_contract_zh.md`（A10 / B4 / B8）

---

## 目录

1. 设计哲学与目标
2. 参考产品取舍
3. 档位化（capability / quality tier）
4. 分层架构
5. 核心模型：Scene / Template / Instance / Override 三层
6. 身份与引用（LocalEntityId / 具名引用 / StableGuid / PersistentId / 跨场景软引用）
7. 覆盖系统：属性级 override / 结构 override / 嵌套变体继承
8. 实例化管线与数据导向快路径
9. 嵌套、变体与组合（prefab 套 prefab / variant / level）
10. 序列化格式（架在 prism_asset 单文件资产包之上）
11. 常驻档位与按需物化（residency tier / proxy ⇄ ECS）
12. 子场景流送与世界系统接缝（additive streaming）
13. 热重载与 override 保全传播
14. 确定性与回滚
15. 持久化与存档（override delta / PersistentId / 与 world_persist 分工）
16. 事件、变更与世界集成
17. 可观测性与诊断
18. 性能工程
19. 易用性与 API 人体工学（具名实体 / override DSL / prelude）
20. crate 分层与模块布局
21. 契约、不变量与版本化
22. 路线图（M0–M6）与基准即规格
23. 诚实边界与风险
24. AAA 高级功能增补
25. 基准即规格：量化目标与验收门槛
26. 测试与验证策略
27. 实现进度（Implementation Progress）
28. 场景实例空间索引（scene-scoped instance spatial index）

---

## 1. 设计哲学与目标

场景系统是「作者在编辑器里摆出来的世界」与「运行时活在 ECS 里的实体」之间的桥梁。关卡、预制体、敌人模板、UI 层、测试场景——它们都不应各写一套「序列化实体→反序列化→接层级→改一个字段→重新实例化」。`prism_scene` 把这件事统一成**一个一等概念 Scene（实体子树模板）**：作者只认 scene，关卡与预制体不是两种东西，而是同一模型的组合与被组合（借 Godot 的「一切皆场景」）。

**一句话定位（设计目标）**：`prism_scene` 是 Prism 的「作者态内容真相」——以实体子树模板为单位，统一稳定局部身份、属性与结构覆盖、typed 嵌套实例、确定性实例化、持久化快照、reload plan 与常驻调度语义。当前 crate 已提供完整的 crate-local runtime contract；资产文件接线、bake/CAS、空间流送触发、proxy⇄ECS 执行和 GPU 资源上传由上层系统消费本 crate 的稳定数据契约。

与旧 `bevy_scene` 的根本差异在于三条翻转：

| 维度 | `bevy_scene`（弃用） | `prism_scene`（clean-slate） |
|---|---|---|
| 序列化 | 反射 serde（逐实体逐组件、慢、体积大、需运行时类型解析） | schema 稳定二进制 + 稳定字段 id + 列块 mmap 零解析；热路径零反射 |
| 实例化 | 逐实体 spawn + 逐组件 insert | 按 archetype 列块 memcpy + 一次性 remap（数据导向快路径） |
| 覆盖 | 场景覆盖粒度粗、丢失基体更新 | **属性级稀疏 override**（Unity modifications 形态）+ 嵌套变体叠栈 |
| 规模 | 实体即对象，百万静态撑爆 archetype | 常驻档位 + proxy + 按需物化，交互内容才进 ECS |
| 真相定位 | 场景文件为中心、无空间索引 | scene 是逻辑真相，世界系统为其上的流送基座 |

> **实现状态说明**：当前代码已提供事务化 `spawn_scene`、带 typed decoder registry 的结构与属性 override replay、typed 嵌套实例、模板/manifest codec、持久化 capture、reload plan 和确定性 residency scheduler。文件 I/O、空间索引、proxy⇄ECS 执行、CAS/mmap 与 GPU 资源接线不属于本 crate 的职责；其输入输出契约已在 §4、§10–§16 中固定。

四条总目标（按权重）：

1. **易用（本设计首要权重）**：属性级 override 做满——实例改一个字段，基体后续更新其余内容时实例自动吃到、被改字段纹丝不动；具名局部实体让 override API 用名字而非裸编号；`#[derive]` 不强加于用户（Scene 是数据资产），组件只需 `prism_reflect` 可见即可被覆盖/热改；失败软降级发诊断不 panic。所见即所得的编辑器 live 迭代是第一公民。
2. **性能**：实例化走「列块 memcpy + 偏移驱动 remap」热路径，烘焙期把纯属性 override 预合成进计划、运行期不碰反射；COW 载荷让 N 个相同 prefab 的内存亚线性增长；archetype 预留 + `prism_tasks` 分片并行；mmap 零解析冷加载。
3. **效果（能力）**：嵌套 prefab、变体继承、关卡组合、additive 子场景流送、常驻档位（交互/流送/proxy）、proxy ⇄ ECS 按需物化、保 override 热重载、确定性回放——覆盖从「单个预制体」到「行星级大世界作者内容」的全谱。
4. **确定性**：固定模板 GUID + schema 版本 + 实例化参数 ⇒ 实例化顺序、Entity 分配、`PersistentId`、override 重放全可复现，对接 `prism_ecs` 的 `determinism`/rollback 档位与存档/网络。

设计信条（承接 Prism 范式）：

- **一切皆 scene**：level = 一棵顶层 scene（散放实体 + 嵌套实例节点）；prefab = 可被嵌套的 scene；variant = 「基体软引用 + override 集」的薄 scene。单一模型，组合对称。
- **override 是稀疏 delta**：实例只存「相对模板的差异」，不存全量；基体是唯一数据源，实例是叠加其上的透明层。
- **成本正比于差异**：没有 override 的实例几乎零额外内存（COW 共享模板列）；没被改的字段热重载自动传播。
- **三重门控**：capability × quality tier × feature flag——属性级 override / 热重载 / 流送 / 持久化 / 按需物化任意路径可降级或编译期裁剪。
- **诚实标注**：二进制模板不可逐行 diff、整模板粒度的某些合并局限、沙盒无 GPU 的性能目标均为 design target——如实写明（§23）。

---

## 2. 参考产品取舍

借形态不抄码，只在**架构/算法层**借鉴，不复制任何源码。

| 产品 | 借鉴点 | Prism 落法（本文） |
|---|---|---|
| **Godot：一切皆场景 / 场景即预制体 / 场景嵌套与继承 / `PackedScene`** | level 与 prefab 统一为「实体子树模板」，组合与被组合对称；`PackedScene` 预打包为实例化快路径 | §5 单一 Scene 概念；§8 实例化计划即 `PackedScene` 形态 |
| **Godot：local-to-scene 资源** | 某些资产按实例唯一化（如每实例一份可变材质） | §11 per-instance 复制标记 |
| **Unity：Prefab modifications 稀疏修改跟踪** | 实例只存「相对基体的属性 delta」，基体更新非改字段自动传播 | §7 属性级 override 核心 |
| **Unity：Prefab Variant / Nested Prefab** | 变体 = 基体 + override；嵌套 prefab 多层叠栈 | §7/§9 override 叠栈、变体即薄模板 |
| **Unity：一键还原 / 应用回基体 / Prefab Stage** | 编辑器可枚举 override 做还原、应用、隔离编辑 | §7 冲突与可视化、§19 编辑器 API |
| **Unreal：World Partition 隐式空间网格 / 数据层** | 子场景按空间网格隐式流送、数据层开关 | §12 流送、§11 档位（委托世界系统基座触发） |
| **Unreal：Level Instance / Packed Level Actor** | 子关卡作为可复用、可流送、可烘焙打包的实例单元 | §9 嵌套实例节点、§8 烘焙打包 |
| **Unreal：HLOD 分层代理** | 远景用廉价分层代理替代,交互时才物化 | §11 proxy 档位 + 按需物化 |
| **Unreal：OFPA 每对象文件化** | 每被改对象的 override 独立持久、协作粒度细 | §15 持久化（override delta + PersistentId） |
| **数据库列存 SoA（Arrow/Parquet）** | 按 archetype 列块连续、只拉需要的列、mmap 零解析、内容寻址去重 | §8 实例化计划列式、§10 序列化 |
| **COW / 持久化数据结构** | 共享不可变模板列，写时才复制 | §8 COW 载荷、§18 内存 |
| **事件溯源（Event Sourcing）** | override 作为可确定性重放的 delta 序列（仅借回放形态，不引入并发真相源） | §7 override replay、§14 确定性 |
| **flecs `IsA` prefab 继承** | 模板即数据、继承链、通配 | §9 变体继承（数据层，不走运行时查询） |
| **UE Nanite / Horizon-Decima：tile 流式代理** | 远景簇用合并代理/impostor、近景物化真实例 | §11.4 HLOD 簇 + 切换契约 |
| **Parquet / git：内容寻址去重** | 相同列块全库单份、内容哈希索引、冷热分段 | §8.5 列去重与缓存微架构 |

**综合**：以 **Godot 统一场景模型** 为骨架，**Unity 属性级 override + 嵌套变体** 为易用性皇冠，**Unreal World Partition / Level Instance / HLOD / OFPA** 为规模与流送与协作粒度，**列存 SoA + COW + mmap** 为实例化与内存性能，**事件溯源回放形态** 为确定性与持久化。全部走 feature/档位门控，默认只付「加载 + 实例化 + 整树卸载」的最小成本。

---

## 3. 档位化（capability / quality tier）

三重门控：**capability（平台/构建能力）× quality tier（运行时质量档）× feature flag（编译期裁剪）**。任何高级路径都可降级或编译期移除，核心路径永远可用。

| 能力 | feature | 默认 | 降级形态 |
|---|---|---|---|
| 核心模型（模板/实例/实例化/整树卸载） | 恒开（`no_std+alloc`） | 开 | 不可降级，是最小内核 |
| 属性级 override | `override`（默认开，易用优先） | 开 | 关则退化为「整组件覆盖」粗粒度 |
| 结构 override（增删实体/组件） | `override` | 开 | 关则实例只能改属性不能改结构 |
| 嵌套/变体 | 恒开 | 开 | 单层无变体仍可用 |
| 异步加载/流送 | `async_io` | 开（std） | 关则仅同步 `spawn_scene_now` |
| 热重载 | `hot_reload` | 开（dev） | release 关，省监听与 diff 开销 |
| 编辑器集成（override 枚举/导出模板） | `editor` | 关 | 关则无反射枚举、无运行时导出 |
| 确定性/回滚 | `determinism` | 关 | 关则实例化顺序不保证跨平台一致 |
| 持久化/存档 | `persist` | 关 | 关则无 `PersistentId`/override delta 存档 |
| 按需物化（proxy ⇄ ECS） | `residency`（需世界系统基座） | 关 | 关则所有 scene 内容直接整体实例化 |

quality tier（运行时）示例：实例化预算（每帧物化上限）、流送半径、proxy 密度、COW 粒度均随 tier 调。capability 示例：无 `prism_asset` 的 `gpu_stream` 能力时，proxy 走 CPU 常驻而非 GPU 直传。

---

## 4. 分层架构

```
作者态 ───────────────────────────────────────────────
  prism_scene            唯一内容模型:Template / Instance / Override / 嵌套 / 变体
         │               (作者只编辑 scene;level = 顶层 scene + 嵌套实例节点)
         ▼
烘焙期 ───────────────────────────────────────────────
  prism_scene_bake       （目标）scene 作者数据 → 扁平化「实例化计划」+ 预合成纯属性 override；当前实现边界见 §27
         │               + 空间切片 + 常驻档位标注(interactive/streamed/proxy)
         ▼
运行态 ───────────────────────────────────────────────
  prism_scene(runtime)   spawn_scene / override 读写 / 热重载 / despawn_scene
         │               ▲ 依赖闭包就绪事件(prism_asset EDL)
         ▼               │
  prism_ecs              批量预留 + chunk 列写入 + serialize + determinism
  prism_asset            StableGuid / 软引用 / 依赖图 / 单文件包 / Modified
  prism_transform        关系驱动层级接层级
         ▲
         │ (本 crate 向上提供「作者内容单元」契约)
世界系统基座(另文,去 Bevy 多 crate)─────────────────────
  prism_world_stream     空间索引 + 流送 VM + GPU 直传 → 触发 Tier B 实例化
  prism_world_residency  proxy ⇄ ECS 升降级 → 调用本 crate spawn/despawn + override
  prism_world_persist    存档/多人 → 存本 crate 产出的 override delta + PersistentId
```

模块职责：

- **`prism_scene`（本文核心 crate）**：模板/实例/override 的运行期数据结构与 API、实例化引擎、热重载、确定性重放。`no_std + alloc`，`forbid(unsafe_code)`。
- **`prism_scene_bake`（目标，配套 `std` crate）**：完整目标为离线把 scene 作者图编译为 `InstantiationPlan` + 预合成 override + 空间切片 + 档位标注，产出 `.scene.prism`/`.prefab.prism` 资产包。当前仅实现显式 canonical component rows → SoA/template/PRST bytes 的有限切片，缺项见 §27；对标 Godot `PackedScene`、UE Level 打包是设计参考，不代表功能等价。
- **边界清晰**：本 crate 不定义组件语义（只搬运 reflect 可见数据）、不做文件 IO（经 `prism_asset` + VFS）、不做格式解码、不做大世界空间索引/流送调度（归世界系统基座，本 crate 只被其调用）。

---

## 5. 核心模型：Scene / Template / Instance / Override 三层

只有一个一等概念 **Scene**（= 实体子树模板），运行时分三层表示：

```
Template（模板,磁盘/常驻态,不可变,可共享,可 mmap）
   │  含:InstantiationPlan + 依赖清单 + 具名表 + 嵌套清单 + 档位标注
   │ spawn_scene()
   ▼
Instance（实例,运行态,活在 ECS 的实体子树）
   │  根实体挂 SceneInstance{ template, root, remap, overrides }
   ▼
Override（覆盖,稀疏 delta,挂在 Instance 上)
      含:属性覆盖集 + 结构覆盖集(§7)
```

### 5.1 Template（模板）

```rust
/// 一个 scene 资产的运行期常驻表示；目标由 prism_scene_bake 产出、prism_asset 加载（当前链路未完成，见 §27）。
pub struct SceneTemplate {
    guid: StableGuid,                 // 复用 prism_asset 身份,随文件走
    plan: InstantiationPlan,          // 扁平化实例化计划(§8)
    names: NameTable,                 // 具名局部实体: name → LocalEntityId
    nested: Box<[NestedSlot]>,        // 嵌套实例节点(§9)
    deps: Box<[SoftHandle<ErasedAsset>]>, // 依赖闭包(嵌套子模板 + 引用的网格/材质/音频…)
    schema: SchemaVersion,            // reflect 字段 id/版本,迁移用(§21)
    tiers: ResidencyPlan,             // 常驻档位标注(§11),可空
}
```

Template **不可变、可被任意多实例共享**。它本身是一种 `prism_asset` 资产类型（`Asset for SceneTemplate`），因此天然获得 `Handle`/`SoftHandle`/依赖图/热重载/单文件包。

### 5.2 Instance（实例）

实例化在 ECS 里产出一棵实体子树；根实体挂一个锚组件：

```rust
#[derive(Component)]
pub struct SceneInstance {
    template: SoftHandle<SceneTemplate>, // 来源模板(软引用,支持卸载/热重载)
    remap: RemapTable,                   // LocalEntityId → Entity(本实例专属,见 §6)
    overrides: Option<Box<OverrideSet>>, // 该实例的覆盖集(无覆盖时为 None,零成本)
    persistent: Option<PersistentId>,    // 存档/网络定位(§15,persist 档位)
    residency: ResidencyState,           // 当前常驻档位(§11)
}
```

`remap` 让「模板内的 LocalEntityId」映射到「本实例的活 Entity」；`overrides` 为 `None` 时实例零额外内存（COW 共享模板列，§8）。

### 5.3 Override（覆盖）

见 §7。核心是**稀疏**：只存被改过的字段/结构,基体是唯一数据源,实例是叠加其上的透明层。

**对称性（借 Godot）**：Template 内部可引用别的 Template（§9 `NestedSlot`）。一个 level 就是一棵顶层 Template：散放若干实体 + 若干嵌套实例节点（各带局部 override）。level 与 prefab 不是两套机制。

---

## 6. 身份与引用

四种 id，各司其职——这是「实例化后内部引用不串台、跨会话可定位」的正确性基石。

| id | 作用域 | 位宽/形态 | 用途 |
|---|---|---|---|
| `LocalEntityId` | 单个 Template 内 | `u32`，从 0 连续 | 模板内实体编号；模板内部的实体值字段（父指针/关系目标/挂点）全存它 |
| 具名引用 `NameTag` | 单个 Template 内 | 字符串 → `LocalEntityId`（烘焙期入 `NameTable`） | 让 override/查询 API 用名字而非裸编号（§19） |
| `AssetIndex`/`Entity` | 进程内 | `prism_ecs` 代际槽 | 实例化后的活实体 |
| `StableGuid` | 跨构建 | 128-bit | 模板本身的身份（复用 `prism_asset` 内嵌 GUID） |
| `PersistentId` | 跨会话/存档/网络 | 128-bit（确定性派生） | 定位「某实例内的某实体」用于存档回灌/网络复制（§15） |

### 6.1 实例化 remap（内部引用不串台）

模板的 `InstantiationPlan` 里所有「实体值字段」存 `LocalEntityId`。实例化：

1. 向 `prism_ecs` **批量预留** `plan.entity_count` 个实体；
2. 建 `RemapTable`（本质 `Box<[Entity]>`，下标即 `LocalEntityId`，O(1) 查）；
3. 列块 memcpy 时，对标记为「实体值」的字段槽做一遍 remap（偏移在烘焙期已算好，无反射）。

**关键不变量**：实例化后，模板内部的引用**仍指向本实例内部**（经本实例 `remap`），绝不串到别的实例。多次实例化同一模板，各自独立 remap 表、各自独立子树。

### 6.2 `PersistentId`：确定性派生

```
PersistentId = hash128(
    实例根所在的 StableGuid 链(顶层场景 GUID → 嵌套路径的各子模板 GUID)
    ‖ 该实体的 LocalEntityId 在其所属模板内的路径
)
```

- **确定性**：相同作者内容 + 相同实例化位置 ⇒ 相同 `PersistentId`，跨会话/跨机一致。
- **稳定**：实体在场景内移动/改名不变（基于 LocalEntityId 而非运行期 Entity）；只有作者重排 LocalEntityId 才变（迁移时提供映射，§21）。
- **用途**：存档只需存「`PersistentId` → override delta」；回灌时按 id 定位实体施加 delta；网络复制按 id 寻址（OFPA 形态）。

### 6.3 跨场景软引用

模板 A 想引用「别的场景里的某实体」→ 存 `CrossSceneRef { scene: SoftHandle<SceneTemplate>, local: LocalEntityId }`。实例化按 `prism_asset` 依赖闭包就绪后解析为活 `Entity`；目标未加载/已卸载时降级为 `None` 并发 `DanglingRef` 诊断，**不 panic**。跨场景引用是弱约束，生命周期由各自实例独立管理。

---

## 7. 覆盖系统（皇冠：易用性天花板）

本设计把 override 粒度**做满到属性级**（易用优先，§1 首要权重）。目标是 Unity modifications 级体验：**实例改一个字段，基体 prefab 后续更新其余内容时实例自动吃到，被改字段保留**。做好这个，scene 才算 AAA。

### 7.1 两类 override

**(a) 属性覆盖（property override）** —— 走 `prism_reflect` 字段路径：

```rust
pub struct PropertyOverride {
    target: LocalEntityId,       // 哪个实体
    component: ComponentTypeId,  // 哪个组件
    path: FieldPath,             // reflect 字段路径,如 "transform.translation.x"
    value: ReflectValue,         // 覆盖值(序列化态)
}
```

一个实例的属性 override 集**稀疏**（只存被改过的）。实例化/重建时：先按模板铺基值，再 replay 属性 override 集；被覆盖的 `(target, component, path)` 打标记，基体热重载时**跳过**这些标记、其余照更新（§13）。

**(b) 结构覆盖（structural override）** —— 增删实体/组件：

```rust
pub enum StructuralOp {
    AddEntity    { local: LocalEntityId, parent: LocalEntityId, archetype: ArchetypeSignature, data: RowBlob },
    RemoveEntity { local: LocalEntityId },                 // 删掉模板里的实体
    AddComponent { target: LocalEntityId, component: ComponentTypeId, data: ComponentBlob },
    RemoveComponent { target: LocalEntityId, component: ComponentTypeId },
}
```

`AddEntity` 分配的 `LocalEntityId` 落在模板编号空间之外的保留段（§6），避免与基体冲突、且热重载重排基体时实例新增实体不受影响。

### 7.2 override 集结构与去重

```rust
pub struct OverrideSet {
    properties: SparseMap<(LocalEntityId, ComponentTypeId, FieldPath), ReflectValue>,
    structural: Vec<StructuralOp>,
}
```

- 属性 override 按 `(target, component, path)` 唯一键去重，后写覆盖前写。
- 存储用稀疏结构（`SparseMap`），没被改的字段零占用——这是「成本正比于差异」的落点。

### 7.3 嵌套变体继承（Prefab Variant）

变体 B「继承」A，本质上 **B 的模板就是「A 的 `SoftHandle` + 一组 override」**（薄模板，不复制 A 的数据）：

```
实例化 variant 实例 I(基于 B,B 基于 A):
  1. 实例化 A 的 plan            → 基值
  2. replay B 的 override 集      → 变体层
  3. replay I 自己的 override 集  → 实例层
```

override 可**叠栈多层**（A ← B 变体 ← C 变体 ← … ← 实例），每层都是稀疏 delta，自底向上重放。这就是 Unity nested prefab variant 的形态，但用 `prism_reflect` 字段路径表达、纯数据、可确定性重放（§14）。

**冲突语义**：上层 override 覆盖下层同键；结构删除（`RemoveEntity`）后，针对被删实体的下层属性 override 成为「孤儿」，重放时丢弃 + 发 `OrphanOverride` 诊断（§23）。

### 7.4 编辑器可视化与操作（`editor` 档位）

override 集是结构化、可枚举的，为编辑器预留一等操作（借 Unity Prefab Stage）：

- **枚举**：列出某实例所有 override（哪些字段/结构被改），复用 `prism_reflect` 做属性面板高亮。
- **一键还原（revert）**：删除某条 override → 下次重建回落基值。
- **应用回基体（apply）**：把实例的某条 override 写回其模板（改 `.prefab.prism`），所有兄弟实例随之更新。
- **隔离编辑（prefab stage）**：以空实例化方式单独编辑一个模板，保存即热重载所有实例。

### 7.5 预合成优化（性能,见 §8）

纯属性 override（无结构变化、无跨实例依赖）在**烘焙期可预合成**进实例化计划的列值——即把 override 直接写进该实例专属的列快照，运行期**不再 replay、不碰反射**。只有「运行时动态改的 override」或「含结构变化」才走运行期 replay。这让「作者态改好的 prefab 实例」实例化等同于「普通模板」实例化（§8 量化目标）。

---

## 8. 实例化管线与数据导向快路径

性能皇冠。核心思想：**实例化不是「逐实体 spawn + 逐组件 insert」，而是「按 archetype 列块 memcpy + 一次性 remap」**，借列存 SoA 形态（对标 Godot `PackedScene` 的预打包 + 数据库列块）。

### 8.1 烘焙期：扁平化为实例化计划

```rust
pub struct InstantiationPlan {
    entity_count: u32,
    groups: Box<[ArchetypeGroup]>,       // 按 archetype 分组,组内列式连续
    entity_valued_fields: Box<[FieldSlot]>, // 需 remap 的实体值字段位置(偏移已算好)
    hierarchy: Box<[(LocalEntityId, LocalEntityId)]>, // (child, parent)
    reserved_local_base: u32,            // 结构 override 新增实体的 LocalEntityId 起点
}

pub struct ArchetypeGroup {
    signature: ArchetypeSignature,       // 该组组件集
    locals: Box<[LocalEntityId]>,        // 组内 n 个实体
    columns: Box<[Column]>,              // 每组件一列,n 个值连续(SoA blob,对齐,可 mmap)
}
```

### 8.2 运行期：实例化热路径

```
spawn_scene_now(template, root_transform) -> SceneInstanceId:
  1. prism_ecs.reserve(entity_count)                 // 一次性批量预留,不逐个分配
  2. remap = Box<[Entity]>  (下标 = LocalEntityId)    // O(1) 映射表
  3. for group in plan.groups:
        chunk = prism_ecs.reserve_chunks(group.signature, group.locals.len())
        for col in group.columns:
            memcpy(chunk.column(col.id), col.blob)    // 整列拷贝,无逐实体 set
  4. for slot in plan.entity_valued_fields:
        patch(slot, remap[slot.local_value])          // 偏移驱动 remap,无反射
  5. 接层级(prism_transform 关系,按 hierarchy)
  6. 施加运行期 override(若有,§7.5 预合成的已在列里)
  7. 递归嵌套槽(走依赖闭包,§9/§12)
  8. 挂 SceneInstance 根组件,返回 id
```

### 8.3 性能手段细化

- **COW 载荷**：`Column.blob` 不可变、被多实例共享（`Arc<[u8]>` 形态）；只有「含 override 的列」或「含 remap 的实体值列」走写时复制，其余实例间直接共享底层缓冲。**N 个相同 prefab 的内存亚线性增长**（仅差异 + remap 表 ×N）。
- **archetype 预留**：计划带 `signature`，实例化前一次性为目标 archetype 预留容量，避免途中反复搬迁 chunk。
- **并行实例化**：多个独立实例（如一片森林 100 棵相同树）走 `prism_tasks` 分片并行；各实例 remap 表互不相交、写入各自 chunk 段，**无锁**。
- **零反射热路径**：reflect 只在烘焙期用于生成计划、算字段偏移、预合成 override；运行期全是偏移驱动 memcpy + remap。
- **mmap 零解析冷加载**：`Column.blob` 对齐布局，`prism_asset` 单文件包可直接映射为运行期 column，不解析（§10）。
- **确定性顺序**：`LocalEntityId` 连续、remap 按序、Entity 批量预留顺序确定 ⇒ 对接 `prism_ecs` 的 `determinism`/rollback（§14）。

### 8.4 异步实例化（`async_io` 档位）

当模板或其嵌套/引用资产未常驻时，`spawn_scene(soft_handle)` 走异步：`load_soft` → `prism_asset` 依赖闭包就绪事件 → 回到 §8.2 热路径实例化 → 发 `SceneInstantiated` 事件。调度走 `prism_asset` EDL，不自建。

### 8.5 内存与缓存微架构（content-addressed 去重 / SIMD remap / 预取）

更细的性能工程，借数据库列存引擎（Parquet/git 内容寻址）与 Nanite 流式思路，全在 CPU 侧经典数据结构，无 GPU 依赖假设。

- **内容寻址列去重**：烘焙期对每条 `Column.blob` 取内容哈希，全资产库内相同列只存一份（相同网格引用列、默认组件列大量重复）；实例化按哈希索引直接映射 mmap 页，不复制。磁盘与常驻双降。
- **冷热列分段**：列按 64 字节对齐，按组件访问热度分「热列/冷列」两段（借 ECS archetype 的 hot/cold split）；remap 只触碰「实体值列」这一热段、不扫冷段，减少 cache miss。
- **SIMD remap**：`entity_valued_fields` 的偏移表排序后批量加偏移，remap 为「向量化 gather + add」而非逐字段分支；`LocalEntityId → Entity` 表连续、下标直取、无哈希。
- **软件预取与 madvise**：实例化按组顺序 `prefetch` 下一列块首址掩盖内存延迟；mmap 冷加载对首批交互列 `madvise(WILLNEED)`、对 proxy 列 `madvise(RANDOM)` 惰性拉取。
- **双缓冲 remap 快照**：确定性档位下 remap 表可快照供回滚复用，不重算（§14）。
- **跨嵌套零拷贝**：嵌套子模板的只读列与父实例共享同一 mmap 页，仅差异 + remap 独立（§8.3 COW 延伸到跨层）。
- **分配器友好**：实例化批量预留一次成型（§8.2），避免途中 realloc；despawn 整树归还连续区间给 `prism_ecs` 空槽池，降碎片。

---

## 9. 嵌套、变体与组合

### 9.1 嵌套实例节点

Template 内一个嵌套槽：

```rust
pub struct NestedSlot {
    child: SoftHandle<SceneTemplate>, // 子模板(软引用,可独立卸载/热重载)
    root_local: LocalEntityId,        // 子树实例化后挂到本模板哪个实体下
    overrides: OverrideSet,           // 本模板对子模板的覆盖(变体层)
    residency: ResidencyHint,         // 该嵌套的档位提示(§11)
}
```

- **深度嵌套**：A 含 B 含 C，实例化按依赖闭包**自底向上就绪**、**自顶向下接层级**。
- **防环**：嵌套图在烘焙期做环检测（复用 `prism_asset` 依赖图的 Kahn 拓扑 + 环检测），自引用/循环报错 + 诊断。

### 9.2 变体即薄模板

变体 B 的磁盘载荷只有 `{ base: SoftHandle<A>, overrides }`，不复制 A 的数据：

- **省磁盘**：变体文件极小。
- **基体更新自动继承**：改 A，所有变体 + 变体的实例在热重载后吃到（除被各层 override 的字段）。
- **多层继承**：A ← B ← C 链式，实例化按 §7.3 自底向上叠栈重放。

### 9.3 组合：level 即顶层 scene

一个关卡 = 一棵顶层 Template：

- 散放实体（关卡专属几何/灯光/触发器）直接在 plan 的 groups 里；
- 大量重复内容（树、路灯、建筑模块）作为嵌套实例节点，各带位置/微调 override；
- 子关卡（室内、建筑内部）作为可流送的嵌套槽（§12），进范围才实例化。

这正是 UE Level Instance / Packed Level Actor 的形态：关卡可复用、可嵌套、可烘焙打包，但统一在 scene 模型下，无单独「关卡」类型。

### 9.4 实例变体级联刷新

同一模板的多棵树共享同一份与实例无关的描述数据（plan、列目录、嵌套槽、dependency 闭包），所以「某棵树的实例状态变了」不该退化成「整棵树按描述符重算一遍」。v0.7.0 把这条路径拆成两半：

- **解析一次**：`ResolvedTemplate` 是 `Arc` 共享的解析产物（描述符校验、locals 布局、列数、嵌套子节点、环/深度、实例成本）；`NestedResolver` 按模板身份记忆化，N 棵同模板树只查、只校验、只遍历一次嵌套图。
- **只重建受影响的树**：`variant_targets` 比较 live `SceneInstance` 的 override / `persistent` / `tier` 与期望变体，返回偏离者；未列出的树一个实体都不动。重建走 `stage_cascade_replacement` + `NestedTreeStage::commit`，退休点与 v0.6.0 完全一致。

级联判定分三级：`Instance`（描述符不变，复用产物、只重建偏离树）、`Descriptor`（同 guid 内容变了，该身份必须重新解析，嵌套闭包内的树一起失效）、`Identity`（换模板 = 换变体，不能原地替换，stage 前以 `TemplateIdentityMismatch` 拒绝）。批量路径跨树共享 `max_instances`：`instance_cost × targets` 在第一个 stage 之前判定，超限直接 fail-closed；先全部 stage、再全部 commit，任一步失败逆序 `discard`，旧树全存活、失败不产生实体。

证据（`pkg/prism_scene/text/unit/nested_cascade.rs`）：3 棵链式树逐棵 spawn 共 9 次 `provider.template()` 读，resolver 对 3 个唯一身份只读 3 次、二次 `resolve` 返回同一 `Arc`，用该产物刷新时模板读为 0；改写 tree1 的实例状态后 `variant_targets == [1]`，刷新后 `entity_count` 不变、tree0/tree2 的实体与组件快照逐位相等、tree1 旧实体全部消失且新根带新状态；批量在第 2 棵 stage 失败时（4 轮重复）三棵旧树逐个可解析、`entity_count` 不变、旧句柄仍可 `despawn_tree` 回收 18 个实体，串行运行时泄漏计数增量恰为 `(0, 0)`；`max_instances = 8 < 9` 与 `max_depth = 1` 都在 stage 前被拒且世界零改动。

### 9.5 稳定实体原地更新与 typed component 迁移

9.4 的级联刷新仍然是「重建」：新树的 `Entity` 全是新的。只要树的**形状**没变，这个代价就是不必要的 —— 模板改了列值、加了一个组件、删了一个组件，都不应该作废外部子系统手里那张 `Entity` 表。v0.8.0 补上第二条路径：

- **原地更新**（`update_instance_in_place`）：声明布局必须就是 live 布局（组件集合逐 id 相等；声明了 `pairs` 时关系对逐项相等；archetype 无 shared binding），满足则逐 slot 改写列数据，`Entity` 的 id 与 generation 全部不变。
- **typed 迁移**（`migrate_instance`）：允许布局变化。调用方按组件给迁移函数（`FnOnce(&World, Entity) -> Result<Vec<ComponentWrite>, MigrateError>`），函数只能读、不能写；写入集合必须恰好产出声明的目标布局（`(live ∪ produced) \ removed == declared`），少写或多写一个组件都会被 `LayoutNotProduced` 拒绝。
- **树级批处理**（`update_scene_tree`）：按 slot 路径声明候选，一次调用同时产出 `InPlace` / `Migrated` / `Rebuilt` 三类结果与逐树明细（`EntityUpdateReport`），让上层能统计一次升级的代价。

实现是 **prepare / apply 两段**：所有布局校验与所有迁移函数都在 `&World` 上跑完，之后才写第一个组件。因此「失败即世界零改动」不是靠回滚能力换来的，而是因为失败发生时世界根本没被写过 —— 旧树、旧实体、`entity_count()`、archetype 分配、`abandoned_nested_stage_leaks()` 全部逐位不变。apply 阶段在构造上不失败（写入返回值不被当作错误），只有 `LayoutNotApplied`（required components 顺带拉入了依赖组件）与 `ArchetypeMoved` 两条防御性断言会中断，并映射到 `EntityUpdateFailure::Invariant`、逆序 `discard` 已 stage 的世代。

**结构不匹配一律拒绝，不「尽力而为」**：archetype 不同（`ArchetypeMismatch`）、组件集合不同（`ComponentSetMismatch`）、嵌套结构/深度不同（`NestedStructureMismatch` / `MissingNode`）都返回明确变体并把未改动的 `previous` 树交回。原因有三条，都不是保守：①重建会作废外部句柄，而这必须是**调用方**的决定 —— 静默重建等于在「成功」报告里混进一批死句柄，`rebuilt` 计数来自一个它没声明的操作；②缺组件时「补默认值」与「删掉旧值」两种自洽解释给出不同数据，模块没有信息选一个；③archetype 不同意味着兄弟集合或父子关系不同，按 local 顺序「尽量对上」地覆写列会写出类型合法但语义错位的数据，只能在很久以后表现为「树长得不对」。重建因此只在调用方显式声明 `CandidateKind::Rebuild` 时发生，且复用 9.4 之前的 stage-only 原语：同 guid 走 `stage_nested_replacement`（唯一 `commit` 顺带退休前代），换 guid 走 `stage_nested_tree` + `commit` + 显式退休旧子树，发布点仍是同一个 `commit`，所以「半新半旧」在时间轴上没有可观测点。重建后的新根用 `add_relation::<ChildOf>` 挂回**原来的父实体** —— 父实体因为同批的原地更新而身份不变，这正是把重建与更新放进同一批的价值。

一个实现细节值得记下来：`ChildOf` 这类 fragmenting 关系**不在 `ComponentSet` 里**，只体现在 `archetype.relation_pairs()`。因此声明布局的组件列表不写 `ChildOf`，父子身份由 `pairs` 单独固定；反过来，迁移一个嵌套实例的根时声明布局必须包含 live 布局里的全部组件（`SceneInstance` 也在内），常规写法是 `live_layout(..).with_component(new_id)`。静默丢弃 `SceneInstance` 会让实例失去模板身份，所以 `LayoutNotProduced` 如实拒绝是对的。

证据（`pkg/prism_scene/text/unit/entity_update.rs`，12 项）：原地更新后两 slot 的 `Entity::to_bits()` 与更新前逐位相同、`archetype_before == archetype_after`、外部表里的旧句柄仍取到新值（`Marker` 10→11 / 11→12）、`entity_count` 不变；迁移成功例 `Marker` 10→15、新增 `Health == 20`、`archetype_moved == 1` 而身份不变；迁移失败例（第二个 slot 返回 `MigrateError::new(7)`）第一个 slot 的合法改动也没落盘，两实体的 `to_bits()`、`archetype_id`、`entity_count`、泄漏计数逐项不变；三类不兼容各一例（组件集合 → `ComponentSetMismatch`、archetype 变体 → `ArchetypeMismatch`、候选声明 `[1,2,3]` vs live `[1,2]` → `NestedStructureMismatch`，另有 `[1,1]` → `MissingNode`）全部世界零改动；7 实体混合批次（根原地 / 子槽 1 迁移加 `Health` / 子槽 2 换 guid 重建）计数 `in_place=1, migrated=1, rebuilt=1`、`in_place_slots=1`、`migrated_slots=1`，旧重建子树 2 个实体全部退休、新根 `relation_targets::<ChildOf>` 恰为存活的父实体、`entity_count` 7→6、`instance_count() == 3`、泄漏计数不增长。

---

## 10. 序列化格式（架在 prism_asset 单文件资产包之上）

**不另造格式**，直接复用已定稿的 UE 式单文件 `.prism` 资产包（见 `prism_asset_design_zh.md` §13.1）。Scene 是一种资产类型，其载荷段按本节布局。

### 10.1 包内布局

| 段 | 内容 | 对应 §prism_asset |
|---|---|---|
| 身份段 | `StableGuid`（随文件走，移动/改名零成本） | 内嵌 GUID |
| ImportSettings 段 | 烘焙参数（压缩档/档位标注策略/预合成开关） | ImportSettings |
| SourceRecord 段 | 作者源文件哈希/定位（支持重导入） | SourceRecord |
| Dependencies 段 | 所有 `SoftHandle`（嵌套子模板 + 引用的网格/材质/音频…），自动进依赖图 | Dependencies |
| Payload 段 | **实例化计划（或变体 delta）+ override 集 + 嵌套清单 + 具名表 + schema 版本** | Payload |

### 10.2 schema 稳定与零解析

- 组件布局靠 `prism_reflect` 的**稳定字段 id + 版本号**，字段增删走版本迁移（§21），不靠顺序；
- 列 blob **对齐布局**，可直接 mmap 为运行期 `Column`，**不解析**（§8.3）；
- override 的 `FieldPath`/`ReflectValue` 以稳定字段 id 编码，跨版本可迁移。

### 10.3 编辑态/运行态分离

- **编辑态**：`.scene.prism`/`.prefab.prism`，含完整 override 集 + 具名表 + 可重导入源记录，供编辑器热改。
- **运行态目标**：发行打包时经完整 `prism_scene_bake` 产出预合成、剥离编辑元数据的紧凑计划（可进 `prism_asset` 的 `.ucas` 容器），冷加载 mmap 即用。该 cooker/package/mmap 链路目前未完成；当前 bake 切片边界见 §27。
- **文本旁视图**：复用 `prism_asset` 的文本旁视图做 diff（二进制主体不可逐行 diff 的缓解，§23）。

### 10.4 后缀

默认 `.scene.prism`（关卡/场景）、`.prefab.prism`（预制体/变体），复合后缀走 `prism_asset` §9.1 的最长匹配 + 可自定义注册；**类型靠包头而非后缀判定**，后缀仅用于默认 loader 分发。

---

## 11. 常驻档位与按需物化（residency tier）

解决「百万静态内容不能都当活 ECS 实体」的真问题——**不引入平行真相源**，而是给 scene 内容分「常驻档位」，交互内容才进 ECS（借 UE World Partition + HLOD + 按需物化）。

### 11.1 三档常驻

同一棵 scene 可混合三档，烘焙期标注或作者意图：

| 档位 | 语义 | 是否进 ECS | 典型内容 |
|---|---|---|---|
| **Tier A interactive** | 整实例化为活实体 | 是 | 可交互对象、任务点、角色、动态物件 |
| **Tier B streamed** | 子场景块，进范围实例化、出范围卸载 | 进范围时是 | 室内、建筑内部、关卡区块 |
| **Tier C proxy** | 扁平成 SoA proxy 流，贡献 GPU 常驻实例 + 空间记录，**不进 ECS** | 否（除非物化） | 海量静态散布（树/石/草/路灯） |

档位标注写入 `ResidencyPlan`，由世界系统基座的流送 VM 消费（§12）。

### 11.2 按需物化（proxy ⇄ ECS）

Tier C 的 proxy 对象被靠近/交互时，**物化**为一个 Tier A scene 实例：

```
materialize(proxy_obj):
  1. 查 proxy 对应的 SceneTemplate + 变换 + 持久 override(若曾被改)
  2. 走 §8 快路径实例化为活实体子树
  3. 其 PersistentId 定位该 proxy,施加存档里的 override delta(§15)
dematerialize(instance):   // 退离时
  1. 序列化实例的 override delta 回 proxy 持久层
  2. despawn 整树,退回 GPU 常驻 proxy 表示
```

**物化/反物化全是 scene 的 spawn/despawn + override 读写**，无需第二套序列化。迟滞（hysteresis）+ 预算防临界距离抖动（§18/§23）。

### 11.3 local-to-scene（per-instance 唯一化，借 Godot）

某些资产需按实例唯一化（如每实例一份可变材质、独立随机种子）。模板里标 `#[local_to_scene]` 的字段/子资产，在实例化时复制一份实例专属副本，而非共享模板引用。默认共享（省内存），显式标注才唯一化。

### 11.4 HLOD 簇与 impostor 代理（渲染侧接缝）

大世界远景不能逐实例绘制。本 crate 提供「簇声明 + 切换契约」，代理资产由渲染侧烘焙，职责单向（借 UE HLOD / Horizon-Decima 的 tile 代理形态）。

- **簇声明**：烘焙期把一片 Tier C proxy 按空间网格聚成簇（cluster），每簇声明 `{ 代理资产 SoftHandle, 切换阈值, 成员 PersistentId 列 }`；代理资产（合并网格 / impostor 公告板 / 体素化壳）由渲染侧离线产出，本 crate 只持引用与阈值。
- **分层代理**：簇可多级（近→中→远）对应 HLOD 层级，每级一个代理资产，按屏幕空间误差（screen-space error）阈值切换。
- **切换事件**：越过阈值发 `HLODSwitch{ cluster, from_level, to_level }`，渲染侧换绘制表示；本 crate 不绘制、不管 GPU 资源，只发信号与维护成员归属。
- **物化穿透**：玩家进簇交互半径时，被触碰的 proxy 单体按 §11.2 物化为 Tier A 实例，其余仍走代理；物化单体从代理绘制集排除（渲染侧按 `PersistentId` 剔除），避免双重绘制。
- **确定性成簇**：聚簇用固定空间网格 + 稳定排序，跨机一致、簇 id 可复现，供网络/存档按簇寻址（§16.4）。

---

## 12. 子场景流送与世界系统接缝（additive streaming）

### 12.1 additive 加载/卸载

- 子场景作为 `SoftHandle<SceneTemplate>` 是**流送单元**：进范围 → `load_soft` → 依赖闭包就绪 → §8 实例化 → 发 `SceneInstantiated`；出范围 → 按根 `despawn_scene` 整树一次回收（复用 `prism_asset` 释放队列 + `prism_ecs` 层级 despawn）。
- **加法加载**：多个子场景叠加进同一 World，各自一个 `SceneInstance` 根，互不干扰；卸载按根批量回收。

### 12.2 与世界系统基座的契约（本 crate 向上提供）

本 crate **不自建**空间索引/流送调度，由重做后的世界系统基座（`prism_world_stream`/`residency`/`persist`，另文）驱动。契约：

| 世界系统基座调用 | 本 crate 提供 |
|---|---|
| 进入 cell / Tier B 进范围 | `spawn_scene(handle, transform)` → `SceneInstanceId` |
| 离开 cell / 出范围 | `despawn_scene(id)` |
| Tier C proxy 升级 | `materialize(proxy) → SceneInstanceId`（§11.2） |
| proxy 降级 | `dematerialize(id)` → 回收 override delta |
| 存档/多人 | 读写 `PersistentId → OverrideDelta`（§15） |
| 热重载传播 | `SceneReloaded{ instance }` 事件（§13） |

**边界**：本 crate 是「作者内容单元」的实例化/卸载/覆盖引擎；「何时、在哪、按什么预算触发」归世界系统基座。scene 是逻辑真相，基座是其上的流送/常驻/持久化层。

### 12.3 预测式预取、优先级与无缝切换

- **预测式预取**：世界基座给出速度/朝向，本 crate 对「即将进范围」的子场景提前 `load_soft` 走依赖闭包就绪，但延后实例化到真正进范围；预取与实例化解耦，掩盖 IO 延迟（借 UE World Partition 预加载边带）。
- **优先级队列**：实例化/物化任务带优先级（交互 > 视野中心 > 边缘 > 预取），每帧按预算从高优到低优消费（§18.5）；低优任务可被更高优抢占顺延。
- **分帧切片（time-sliced）**：大子场景实例化按 archetype 组切片跨帧完成，每帧只填预算内列块，`SceneInstantiated` 待整树就绪后一次性发（不暴露半成品）。
- **无缝卸载**：出范围子场景先降可见/停更一帧、再整树回收，避免「正被引用时拔除」导致上层句柄瞬断；回收走延迟队列，与加载错峰。
- **接缝一致性**：跨子场景引用（§6.3）在接缝处按 `PersistentId` 延迟解析，两侧加载时序无关，先到先挂、后到补联。

---

## 13. 热重载与 override 保全传播（`hot_reload` 档位）

编辑器 live 迭代的核心：改 prefab 基体，所有实例实时更新，**各实例手改过的字段纹丝不动**（Unity Prefab modifications 体验）。

### 13.1 传播流程

```
prism_asset 对 SceneTemplate 发 Modified:
  1. diff 新旧模板计划(结构 diff + 属性 diff)
  2. for 每个引用该模板的活 SceneInstance:
       a. 保留该实例的 OverrideSet
       b. 用新模板重建基值(对未 override 字段);被标记 override 的字段跳过(§7.1)
       c. 结构变化(模板新增/删除实体):增量施加到实例,尽量原地改而非整树重建
       d. 嵌套/变体:沿继承链自底向上重放(§7.3)
  3. 发 SceneReloaded{ instance } → 渲染/物理刷新驻留
```

### 13.2 保全策略

- **属性保全**：被 override 的 `(target, component, path)` 在重建时跳过，其余照新模板更新。
- **结构保全**：实例 `AddEntity` 的新增实体用保留 LocalEntityId 段（§7.1），基体重排不影响；基体删了某实体但实例对它有 override → 孤儿处理（§23）。
- **句柄保全**：尽量原地改组件数据而非 despawn/respawn，避免实例内 `Entity`/`Handle` 失效（减少上层句柄悬空）。

**当前运行时边界**：`SceneEcsHost::reload_cell` 提供 stage-then-swap 单 cell 所有权事务，`reload_cells_atomic` 与 durable snapshot 变体对调用方给定的多个已加载 sector 按确定性顺序 staging，只有全批 replacement 完成 anchor/实体/binding 验证及要求的 persistence replay 后才切换所有 ownership；可恢复的后续 staging/replay/验证失败会回收已完成 staging 并保留所有旧 cell。该原子性仅覆盖 world-owned ownership map；provider side effect、ECS observer/hook 与外部资源并非事务性，replacement staging 失败前的部分工作必须由 provider 清理。旧实体 teardown hook 在发布后执行；若 hook panic，剩余旧 token 保存在 world-owned retirement queue，可通过 `retry_retired_cells` 重试，不能回滚已经发生的 hook 副作用。stream planner 将 stale resident revision 表达为 `StreamAction::Reload`，runtime coordinator 复用 IO、预算和失败恢复管线；新 manifest 只有在 IO/header 校验和 host commit 全部成功后才替换旧 resident 状态，失败恢复旧 manifest。带 `scene_templates` feature 的 runtime 已有 `SceneTemplateCache`，消费 `Assets<SceneTemplate>` 原子事件快照，维护 GUID 反向依赖并对 Modified/Removed 生成确定性传递失效结果；批次缺失 Added/Modified 快照或重复快照会 fail closed 且不修改缓存；`SceneTemplate` 把依赖报告为不持有 slot 的 soft GUID references。runtime 可将缓存失效映射到 resident manifest 的 scene_key，向 stream scheduler 发出显式预算化 reload 请求，成功提交后清除 pending，失败则保留请求供后续重试。provider 通过 `stage_cell_reload` 构造新 scene，并必须在新组件上 replay 适用的实例 override；带持久化日志的 plan apply 会在 staging 完成后调用 provider 的 typed persistence replay，再由 host 校验新 anchor/全部 residency binding、继承旧 anchor 的 `OverrideSet`、`PersistentId` 和 tier，切换 ownership 并 teardown 旧树。host 无法替 provider 解释组件 schema/decoder。有效 staging 若 host 校验失败由 host 回收；provider 若在构造中途返回错误，则必须自行回收尚未返回的实体及外部资源。嵌套 live instance 级联重建、变体实例自动刷新与 reload plan 到 ECS 的通用 typed apply 仍未完成。整 cell replacement 不保 Entity handle 稳定；typed component/schema migration 仍需注册。

### 13.3 变体与嵌套的级联热重载

改基体 A → A 的变体 B、B 的实例、A 的嵌套引用方全部级联重建（按依赖图拓扑序，`prism_asset` 失效传播驱动）。单测对拍：改一个字段后，所有实例该字段更新、其余 override 字段不变。

**形状未变的改法不必重建**：仅列值/组件集合演进时用 §9.5 的 `migrate_instance` / `update_scene_tree`，`Entity` 身份保留，外部持有的句柄继续有效；只有形状（archetype 变体、组件集合、嵌套结构）变了才转成重建，且必须由调用方显式声明。热重载路径「重建还是原地更新」的取舍由此变成一个可统计的决定：`EntityUpdateReport` 的 `in_place` / `migrated` / `rebuilt` 就是这次重载的升级代价账。

---

## 14. 确定性与回滚（`determinism` 档位）

- **确定性实例化**：固定模板 GUID + schema 版本 + 实例化参数（变换/种子）⇒ `LocalEntityId` 顺序、Entity 批量预留顺序、`PersistentId`、override 重放顺序全可复现，跨平台一致（对接 `prism_ecs` 定点路径）。
- **override 重放可复现**：override 集按稳定键（`(target, component, path)`）排序重放，叠栈顺序固定（§7.3），无 HashMap 迭代序依赖。
- **回滚友好**：实例化/物化是「批量预留 + 列写入」的纯结构操作，可纳入 `prism_ecs` 的 snapshot/rollback 档位；反物化/卸载对称可回滚。
- **种子**：`#[local_to_scene]` 的随机种子由 `hash(PersistentId ‖ 全局 seed)` 派生，确定且实例间去相关。


---

## 15. 持久化与存档（override delta / PersistentId / 与 world_persist 分工）

存档的本质，是把「玩家/系统在运行时对作者内容做的差异」持久下来，下次会话按同一模板叠回去。`prism_scene` 复用覆盖系统这套既有机制：**运行时变更 = 一份新的 override delta**，与作者 override 同形同构，天然可存、可叠、可确定性重放。

### 15.1 存档即 override delta

- 运行时某实例被玩法改了（开过的箱子、击碎的墙、拾走的道具），这些变更以 `(PersistentId, 目标, component, path) → 新值` 记成一份 **运行时 override delta**，键结构与 §7 作者 override 完全一致。
- 读档：实例化模板 → 叠作者 override → 再叠运行时 delta。三层顺序固定（模板基值 → 作者 override → 运行时 delta），确定性可复现（§14）。
- 只存差异：没被玩法碰过的实例，存档里零字节。成本正比于「玩家真正改变过的世界」，不是世界总量。

### 15.2 PersistentId 作为跨会话锚点

- `PersistentId = hash(场景实例链路 ‖ LocalEntityId ‖ 可选作者稳定键)`（§6），跨会话、跨进程稳定，是存档/网络定位实体的唯一键。
- 关卡重排、模板内实体增删，只要作者稳定键不变，`PersistentId` 不漂移；无稳定键的程序化实体由链路派生，重建顺序确定则 id 稳定。
- 孤儿 delta（指向已被模板删除的实体）：读档时软降级，发诊断并丢弃该条，不阻断整档加载（§23）。

### 15.3 与 world_persist 的分工

| 关注点 | 本 crate（prism_scene） | world_persist（另文） |
|---|---|---|
| 产生什么 | 单实例的 override delta（键 = `PersistentId`） | 哪些 cell/区块脏了、何时落盘、分片与压缩 |
| 存什么形态 | 稀疏键值 delta（同作者 override 结构） | delta 的空间分桶 + 版本 + 校验 |
| 何时存 | 不决策（被动响应变更事件） | 决策（预算/节流/退出/检查点触发） |
| 读档物化 | 叠 delta 到实例（§15.1） | 调度哪些块先物化、按需拉取 |

**边界**：本 crate 定义「一份实例 delta 长什么样、怎么确定性叠回」；「海量 delta 怎么分桶落盘、何时落、怎么压缩校验」归 `world_persist`。scene 给语义，持久化基座给工程。

### 15.4 版本迁移下的存档

- 模板 schema 升版（字段改名/类型变化）：存档里的旧字段 id 经 §21 迁移映射转译后再叠加；无法迁移的字段软降级丢弃并诊断。
- `LocalEntityId` 重排迁移映射（§21）保证旧 delta 的目标仍能定位到正确实体。

---

## 16. 事件、变更与世界集成

本 crate 通过 `prism_ecs` 事件总线对外广播生命周期与变更信号，供渲染/物理/脚本/世界基座/编辑器订阅；本 crate 自身不轮询、不反向依赖订阅方。

### 16.1 生命周期事件

| 事件 | 触发时机 | 典型订阅方 |
|---|---|---|
| `SceneInstantiated{ instance, root, template }` | 实例化完成、实体可见 | 渲染注册、物理建代理、脚本 on_spawn |
| `SceneDespawned{ instance, root }` | 整树回收前 | 释放 GPU/物理资源、脚本 on_despawn |
| `SceneReloaded{ instance, changed }` | 热重载重建后（§13） | 渲染/物理刷新受影响驻留 |
| `SceneMaterialized{ proxy, instance }` | proxy 升级进 ECS（§11.2） | 交互系统接管 |
| `SceneDematerialized{ instance, proxy }` | 降级回 proxy | 回收交互态、沉淀 delta |
| `OverrideApplied{ instance, target, path }` | 运行时 override 落地（§15.1） | 存档记脏、网络广播 |

### 16.2 变更粒度与批处理

- 事件按「本帧批」聚合发送（一次流送加载的几千实体 → 一个 `SceneInstantiated` 批 + 实体范围），订阅方批量处理，避免逐实体事件风暴。
- `changed` 载荷携带受影响的 `(target, component)` 集合，订阅方可精确刷新而非全量重扫。

### 16.3 世界集成的单向性

世界基座调用本 crate 的命令式 API（spawn/despawn/materialize，§12.2），本 crate 回以事件。控制流单向：基座决策 → 调用 → 本 crate 执行 → 事件回传。本 crate 不知道「cell/预算/相机」等世界概念，保持内容层纯净。

### 16.4 网络复制与权威（`persist` + 网络层接缝）

多人场景的复制复用覆盖系统，不另立协议真相（借 UE OFPA + replication 形态，纯数据）。

- **复制单元 = override delta**：实体网络状态变化表达为按 `PersistentId` 寻址的 override delta（§15.1），与存档、作者 override 同形；网络层只传稀疏键值 delta，不传全量实体。
- **权威与冲突**：delta 带来源与序号，权威端按稳定键 `(target, component, path)` 合并，高序号覆盖；本 crate 提供确定性合并序（§14），冲突策略由网络层注入（last-write / 权威仲裁）。
- **兴趣管理**：客户端按空间簇（§11.4）或实例订阅相关 delta 流——远处收代理级粗粒度状态，交互区收实例级细粒度。
- **延迟物化一致**：客户端对未物化 proxy 累积 delta，物化（§11.2）时一次性叠加，保证迟到玩家看到的世界状态与权威端逐位一致。
- **边界**：本 crate 定义「状态怎么表达、怎么确定性叠加」；「怎么传、何时传、可靠/非可靠通道、带宽预算」归网络层，另文。

---

## 17. 可观测性与诊断

对接 `prism_diagnostic`，所有热路径与异步路径带计数器与 trace span；失败软降级并留痕，不静默吞错。

### 17.1 计数器

| 计数器 | 含义 |
|---|---|
| `scene.instances.live` | 当前活实例数（分档位：interactive/streamed/proxy） |
| `scene.entities.resident` | 进 ECS 的实体数 vs proxy 态实体数 |
| `scene.instantiate.ns` | 单次实例化耗时分布（p50/p99） |
| `scene.override.count` | 活 override 条目总数（作者 + 运行时） |
| `scene.cow.sharing_ratio` | COW 列块平均共享度（N 实例 / 实际物理列块） |
| `scene.hot_reload.propagations` | 热重载传播次数 / 受影响实例数 |
| `scene.materialize.ns` | proxy ⇄ ECS 物化/反物化耗时 |
| `scene.orphan_overrides` | 孤儿 override 条目数（告警项，§23） |

### 17.2 trace span

- `scene.load`（含依赖闭包就绪子 span）、`scene.instantiate`（含 remap/COW/并行分片子 span）、`scene.hot_reload`、`scene.materialize`、`scene.bake`（离线）。
- span 带模板 GUID + 实例数标签，可在诊断面板按模板聚合定位热点。

### 17.3 不变量断言（debug 档位）

- 实例化后：每个实例内 `LocalEntityId → Entity` 映射双射、层级无环、override 目标全部可解析。
- 热重载后：被 override 字段值未被基体更新覆盖；未 override 字段 == 新基值。
- 这些断言仅在 `debug_assertions` 或显式诊断档位开启，release 热路径零开销。

---

## 18. 性能工程

性能是「数据布局 + 批处理 + 零反射热路径」的结构性结果，不是事后优化。所有数字为 design target（沙盒无 GPU，未实测），编码期以 §25 基准验收。

### 18.1 实例化快路径

- **列块 memcpy**：模板按 archetype 预排成列（SoA），实例化时整列 `copy_from_slice` 进 `prism_ecs` 预留 chunk，而非逐实体逐组件 insert。
- **一次性 remap**：`LocalEntityId → Entity` 批量预留后，所有内部引用（父子、实体引用字段）一次性加偏移重写，不逐个查表。
- **预合成 override**：烘焙期把纯属性 override 合进模板列的「变体视图」，运行期直接 memcpy 合成后的列，不在热路径施加 override（§7.4）。

### 18.2 COW 与内存

- N 个相同 prefab 共享同一份只读模板列（mmap），仅各自的 override delta 与被写字段独立；内存亚线性于实例数。
- 目标：100× 相同 prefab 的常驻内存 < 单份的 ×1.3（§25）。
- proxy 档位（§11）用 SoA 紧凑数组，单 proxy 常驻字节数远小于一个 ECS 实体（无 archetype 元数据/句柄槽）。

### 18.3 并行

- 大批实例化按 archetype 列块分片，`prism_tasks` 并行填充不同 chunk；remap 阶段按实例独立并行；合并阶段无锁（各写各的预留区间）。
- 目标：100× 相同 prefab 并行实例化近线性加速（§25）。

### 18.4 冷加载

- mmap 模板包，零解析直接把列映射进地址空间（§10）；依赖闭包并行预取（`prism_asset` EDL）。
- 首次 touch 触发按页加载，交互内容优先、proxy 数据惰性。

### 18.5 预算、迟滞与回收

- 每帧实例化/物化有时间预算，超预算的任务顺延下帧（世界基座调度，§12.2）。
- 物化/反物化带迟滞阈值，避免 proxy 在升降级边界抖动（§11.2）。
- despawn 整树批量回收，归还 chunk 空槽给 `prism_ecs` 复用；COW 列块引用计数归零才真正释放。

---

## 19. 易用性与 API 人体工学（具名实体 / override DSL / prelude）

易用是本设计首要权重（§1）。目标：常见操作一行、override 用名字不用编号、失败不 panic、所见即所得。以下代码示意「手感」，非最终签名。

### 19.1 具名局部实体

模板内实体可带 `NameTag`，override 与引用用名字而非裸 `LocalEntityId`：

```rust
// 实例化一个预制体,拿到实例句柄
let goblin = scene::spawn(&mut world, goblin_prefab, Transform::at(pos));

// 用名字 override 属性(易用核心):改"武器"子实体的伤害字段
goblin.set(&mut world, local!("Weapon"), |w: &mut Weapon| w.damage = 42.0);

// 名字解析失败 → 软降级发诊断,返回 Err,不 panic
if goblin.set(&mut world, local!("NotExist"), ...).is_err() {
    // 诊断已记录,调用方自行决定
}
```

### 19.2 override DSL

批量 override 用声明式 builder，烘焙期可预合成（§7.4）：

```rust
let elite = scene::variant(goblin_prefab)      // 建变体
    .set("Weapon", Weapon { damage: 80.0, .. })  // 属性 override
    .set("Body",   Health { max: 300.0, .. })
    .add_child("Aura", aura_prefab)              // 结构 override:加子实体
    .remove("Backpack")                          // 结构 override:删子实体
    .bake();                                      // 预合成为新模板视图
```

### 19.3 作者/运行时对称

同一套 `.set()` 既用于作者变体，也用于运行时存档 delta（§15）——用户只学一套语义。编辑器里拖拽改属性 = 调同一 API 产生同形 override。

### 19.4 prelude 与渐进披露

```rust
use prism_scene::prelude::*;   // spawn / despawn / variant / local! / Scene
```

- 常见 90% 场景（spawn/despawn/set 一个字段/建变体）在 prelude 一把梭。
- 高级 10%（手调 archetype 预排、自定义物化策略、确定性种子）在子模块，不污染默认命名空间。

### 19.5 不侵入用户类型

- Scene 是**数据资产**，不要求用户组件 `#[derive(Scene)]`；组件只需 `prism_reflect` 可见即可被覆盖/序列化/热改（§7、§13）。
- 新加一个组件字段，无需改 scene 代码：反射自动纳入覆盖/持久化面。

### 19.6 错误即诊断

所有可失败 API 返回 `Result` 且失败时发结构化诊断（§17），默认软降级（跳过该 override/该实体），绝不因单条内容错误 panic 整个关卡加载。

### 19.7 可发现性、撤销/重做与安全重命名

易用不止于简洁 API，更在于「改错能回退、重命名不碎引用、构建期能提示」。

- **撤销/重做即 override 栈**：编辑器每次改动产生一条带反向补丁的 override 操作入事务栈；undo 施加反向 delta、redo 重放，复用 §7 重放语义，无需单独 undo 子系统。
- **安全重命名**：具名实体 `NameTag` 改名时，编辑器按 `LocalEntityId` 回填所有引用（引用绑 id 不绑字符串，§6），改名零碎引用。
- **构建期可发现**：`local!("Weapon")` 在 `editor` 档位可由构建脚本对模板校验，拼错名字构建期报错而非运行期软降级；release 回落运行期解析。
- **override 预算提示**：实例 override 条目数、偏离基体是否过多（可能该升级为新变体）在编辑器以计数提示（§17 `scene.override.count`），引导作者保持继承而非散改。
- **渐进式复杂度**：90% 用 `spawn/set/variant`；需要时才下沉到 `InstantiationPlan`、自定义物化策略、确定性种子，默认命名空间不被高级 API 污染（§19.4）。

---

## 20. crate 分层与模块布局

### 20.1 crate 拆分

| crate | 职责 | std |
|---|---|---|
| `prism_scene` | 运行时：模型/身份/覆盖/实例化/常驻/流送接缝/热重载/确定性/持久化语义 | `no_std + alloc` 核 |
| `prism_scene_bake` | 目标：离线模板编译（反射 → 稳定列 schema + 预排 archetype + 预合成 override + 依赖闭包）；当前仅显式 canonical rows → SoA/template/PRST bytes，见 §27 | `std`（工具链） |

世界系统拆为另文的 `prism_world_stream` / `prism_world_residency` / `prism_world_persist`，本 crate 只定与其接缝的契约（§12.2、§15.3），不实现它们。

### 20.2 feature 矩阵

| feature | 作用 | 默认 |
|---|---|---|
| `std` | 文件 IO / 线程 / 诊断后端 | 否（核 no_std） |
| `async_io` | 异步流送加载（配合 `prism_tasks`） | 否 |
| `hot_reload` | 监听 `Modified`、保 override 传播（§13） | 否 |
| `editor` | Prefab Stage、拖拽 override、一键 apply/revert（§7.5） | 否 |
| `determinism` | 确定性实例化 + 回滚钩子（§14） | 否 |
| `persist` | 运行时 override delta 产生与读档叠加（§15） | 否 |
| `residency` | 常驻档位 + proxy ⇄ ECS 物化（§11） | 否 |
| `override_runtime` | 运行时施加 override（关掉则只能用预合成模板，极致省运行期） | 是 |

### 20.3 模块布局（`prism_scene`）

```
prism_scene/
  model/        Scene / SceneTemplate / SceneInstance / 节点树
  id/           LocalEntityId / NameTag / PersistentId / 解析器
  override/     OverrideSet / 属性 override / 结构 override / 叠栈
  instantiate/  列块 memcpy / remap / 并行分片 / COW
  residency/    tier A/B/C / proxy SoA / materialize
  stream/       additive load/unload / 世界基座接缝
  reload/       热重载 diff + 保 override 传播
  determinism/  确定性种子 / 重放序 / rollback 钩子
  persist/      override delta / 读档叠加
  serialize/    稳定列 schema 读 / mmap 零解析
  diag/         计数器 / span / 不变量断言
  prelude.rs
```

---

## 21. 契约、不变量与版本化

### 21.1 对下游 crate 的契约

- 向 `prism_ecs`：只经「批量预留 + chunk 列写入 + 层级 despawn」公共 API 写实体，不碰其内部存储；确定性路径走其定点/序分配接口。
- 向 `prism_asset`：模板是一等资产，经 `SoftHandle`/依赖闭包/`Modified`/单文件包；本 crate 不自建 IO/缓存。
- 向 `prism_transform`：层级经其关系驱动 API 建；本 crate 不自建父子存储。
- 向 `prism_reflect`：字段路径/override 值序列化/编辑器属性枚举全经反射；运行时热路径不触反射（仅烘焙/编辑器期）。

### 21.2 核心不变量

- **双射**：实例内 `LocalEntityId ↔ Entity` 一一对应；`PersistentId` 全局唯一且跨会话稳定。
- **叠栈确定**：override 按稳定键排序重放，叠栈顺序固定（§7.3、§14）。
- **稀疏性**：实例只存 delta；零 override 实例零额外内存（§18.2）。
- **软降级**：任何单条内容错误（孤儿 override、解析失败、迁移失败）发诊断并跳过，不阻断整体（§19.6、§23）。
- **单向集成**：世界基座调命令、本 crate 回事件，内容层不反依赖世界概念（§16.3）。

### 21.3 版本化与迁移

- **两个版本空间**：PRST wire version 只描述二进制布局；`SceneTemplate::schema` / runtime manifest schema 描述内容语义。两者必须分别校验，不得因 wire 格式升级而隐式改变内容 schema。
- **已实现的迁移核**：PRST wire v1 可读为内容 schema 1；当前 writer 输出 wire v2，并显式写内容 schema。runtime loader 校验路由 schema 与 payload schema 一致，再用有界、只向前的 `SchemaMigrationRegistry` 逐步迁移到当前 schema；应用可注入语义迁移注册表，每步结果都重新跑模板不变量校验。内置 1→2 仅为字段布局不变时的身份迁移。
- **语义迁移责任**：组件列是 opaque bytes，核心 crate 不猜测字段含义。组件字段增删/改型及字段 id 映射由 schema owner 显式提交 component ID + `FieldPath` 源/目标映射，迁移 registry 拒绝重复源、合并目标和缺失字段；组件 payload 的语义转换仍由 schema callback 负责。相邻版本链缺步骤、回退版本、超预算或迁移后校验失败均显式报错，不静默丢字段。反射驱动字段发现与诊断型可选字段丢弃仍未接入。
- **LocalEntityId 重排迁移**：`LocalEntityMigration` 接受完整 base-id 双射并保留 root id 0；它可迁移 plan locals、层级、FieldSlot、名称、residency tier、nested roots、持久化属性目标与结构操作目标，并按 `FieldSlot` 声明逐行改写列中的实体引用。reserved structural IDs 原样保留。输入缺映射、重复/越界目标、非法/重叠引用槽或输出模板不变量失败时返回错误，不发布部分模板。字段身份映射可同时迁移持久化属性与 sparse overrides 中的 component ID + `FieldPath`，属性值保持 opaque；结构 payload 内的 schema-specific entity reference 仍须 schema callback 转换。跨平台 replay 尚未实现（§13.2、§15.4）。
- **包格式版本**：序列化容器带 magic + version，拒绝不兼容大版本并给出清晰诊断，不静默误读。

---

## 22. 路线图（M0–M6）与基准即规格

每里程碑以可运行基准为验收门槛（§25），不达标不进下一阶段。

| 里程碑 | 内容 | 验收门槛 |
|---|---|---|
| M0 | 模型骨架：Scene/Template/Instance/LocalEntityId + 朴素实例化（逐实体） | 能 spawn/despawn 一棵静态子树，层级正确 |
| M1 | 数据导向快路径：列块 memcpy + 一次性 remap + archetype 预排 | 纯属性 prefab 实例化 < 1µs/实体（§25） |
| M2 | 覆盖系统：属性 override + 结构 override + 叠栈 + 具名引用 | override 一字段、重放确定、API 一行（§19） |
| M3 | 嵌套/变体 + 热重载保 override（`hot_reload`/`editor`） | 改基体一字段，所有实例更新、override 字段不变 |
| M4 | 序列化：稳定列 schema + mmap 零解析 + 单文件包 + 依赖闭包 | 冷加载零解析，依赖闭包并行预取 |
| M5 | 常驻档位 + proxy ⇄ ECS 物化 + additive 流送接缝（`residency`） | 百万 proxy 常驻，交互区按需物化不抖动 |
| M6 | 持久化 delta + 确定性/回滚 + 迁移（`persist`/`determinism`） | 存档只存 delta、读档确定重放、跨平台一致 |

### 22.1 当前实现状态与门槛映射

下表区分 crate-local 功能完成度、已验证证据和跨 crate 边界；性能数字仍必须以目标硬件基准为准，不把未测量目标写成实测结果。

| 里程碑 | 状态 | 当前可验证范围 | 性能目标 / 跨 crate 边界 |
|---|---|---|---|
| M0 | **功能完成** | `SceneTemplate`、`SceneInstance`、`LocalEntityId`、`spawn_plan`、事务化 `spawn_scene`、`despawn_instance`；层级重连、失败回滚、双实例隔离和 anchor 生命周期均有测试 | §25 的绝对微秒目标仍是硬件相关基准，不在 crate 内虚构实测值 |
| M1 | **功能完成** | `InstantiationPlan` 列布局、`materialize_plan_with_limits`、安全 decoder、预算预检、FieldSlot remap、失败回滚、`ScenePlanCost` | 列块/并行/archetype 优化由 `prism_ecs` 与 bake/任务层接入；本 crate 已固定其安全输入输出契约 |
| M2 | **功能完成** | `OverrideSet` 去重、层叠确定性、plan-aware 组件状态校验，以及 registry 驱动的 Add/RemoveEntity、Add/RemoveComponent 与属性原子 replay | decoder 的具体 schema 由应用注册；不对 opaque bytes 做 Rust 类型猜测 |
| M3 | **runtime reload bridge 部分完成** | 有界递归 typed 嵌套、环检测、反向 teardown、失败回滚；`SceneReloadPlan` 提供 persistent-id-first 模板 diff；revision 检测输出独立 `StreamAction::Reload`，runtime 经 `SceneEcsHost::reload_cell` 完成 staged replacement、anchor/binding 校验、provider replay 后的实例/持久化状态保全和发布后旧树回收；`reload_cells_atomic` 和 durable snapshot 变体可对多 cell 先 staging/校验、从一个 persistence log replay，再统一切换所有权，失败时清理已完成 staging；`SceneTemplateCache` 消费原子事件快照并对 GUID 反向依赖闭包确定性失效；失效可映射为预算化 resident reload admission，失败 retry、成功清 pending；`apply_scene_template_assets` 返回完整 invalidation closure 与 resident sector admission；`NestedSceneTreeRegistry` 为显式注册的 live tree 维护稳定 ID 和 root-template 反向索引，只 staging 命中闭包的 tree，失败保留 ownership 与 pending invalidation 并可独立 retry；显式失效 reload 会丢弃同 manifest 的旧 prefetch payload；测试覆盖多 cell 第 N 个 staging 失败回滚、去重、全批发布、durable snapshot replay、依赖级联 admission、nested-tree selective reload 与 failure retry 及同 revision reload fresh payload | tree registration 仍需 spawn owner 显式纳入 registry，且每个 world/app 管理 registry 生命周期；跨 cell/tree 总事务、typed migration plan 到 ECS 的通用 apply、provider staging 中途失败的通用资源回滚仍未完成；旧实体 teardown hook 在发布后执行，不保证 Entity handle 稳定，也不承诺外部副作用回滚 |
| M4 | **部分完成：codec + saved-source cook/publish + runtime owned-load bridge + PRST 借用列视图** | version-1 plan、version-2 template（兼容读取 PRST v1）与 scene-manifest codec；显式 canonical rows → archetype SoA/PRST；CLI 接入 DAG/DDC/CAS/manifest；MANIFEST v4 kind 与 v2/v3 兼容；runtime 有界读取、kind/schema/GUID/依赖校验及有界 schema migration；`TemplateView` / `decode_template_view` 对 PRST v1/v2 做分段等价校验后返回借用列（列数据零分配），`spawn_from_view` 直接从视图事务化实例化纯结构模板，`decode_template` 退化为该视图的 owned 物化薄封装 | 编辑器/反射 source admission、组件语义迁移注册、视图到 typed ECS 的 opaque 列物化通道（需 app 注册 `RowLayout`）、完整作者态导入仍未完成；runtime bridge 已按载荷种类分流——raw/恒等窗口映射载荷经 `TemplateView` 借用列直达（2026-12-31 落地，见 §23），压缩 chunk、低 schema 迁移与非映射后端仍走 owned 并各自计数，故「映射路径零列拷贝」成立、「冷加载零解析」仍不成立 |
| M5 | **调度执行与 proxy visibility 桥接部分完成** | `ResidencyTier` / `ResidencyPlan`、按 PersistentId 稳定排序的实体/字节预算 admission；`SceneHost`/`SceneEcsProvider` 统一传递 `from/to ResidencyState`，支持 direct A↔C transition；`WorldRuntime::apply_plan_with_records` 对 records/action 做重复 ID 与 stale source preflight，host transition 成功后才写回 `state/last_transition_frame`，失败保留已成功前缀；residency batch executor 预解析整批 ECS targets 并保留成功前缀；新增 feature `residency_proxy_host` 装饰真实 `prism_world::SceneHost`，用长期存活的 `ProxyRegistry` 将 u64 residency identity 显式绑定到 sector-local proxy content ID，Tier C visibility flag 在 ECS provider transition 成功后更新；proxy same-sector reload 预检所有绑定 identity，要求 replacement 保留对应 proxy ID，并继承已提交的 visibility 状态，绑定跨 decorator 生命周期保留、sector 成功卸载后清除 | 上层仍须明确注册 residency→proxy content identity，并由 provider 实现 typed ECS materialize/dematerialize 和 override delta 持久化；provider 与 CPU registry 之间不是跨系统原子事务；GPU upload 仍须在 frame boundary 执行；additive 空间接缝及百万规模 benchmark 未完成 |
| M6 | **数据 contract + 通用迁移执行核 + scene snapshot codec + 属性 delta bridge 部分完成，端到端仍未完成** | `PersistentEntityMap`、override delta capture、persistent-id-first reload、结构/属性孤儿诊断、确定性 best-effort plan；PRST v1→v2 wire/content schema 分离及有界迁移注册/执行核；PRSI v1 scene snapshot codec（bounded decode）；`LocalEntityMigration` 完整 base-local 双射与模板/持久化 identity remap；schema owner 提供显式 component ID + `FieldPath` 映射；`prism_world::scene_host` 以显式 entity/field/value-kind registry 将属性快照与 replay 后 `WorldState` 做稀疏双向差分：新增/修改变成字段值、移除生成 `Delete`、未改变字段不产生日志；inverse 从 prior state 精确捕获；provider 必须实现结构化 `ScenePersistenceCapture`、typed `replay_cell_persistence` 与显式 `ScenePersistenceRestoreLayout`；host 在 durable load、单 cell durable refresh/reload 及 atomic multi-cell durable reload 前，从同一 replay 后 `WorldState` 解码 PRSI companion 并将恢复 snapshot 传给 typed provider replay；companion object 必须列入 cell 持久化对象清单，缺失代表首次未保存状态，存在但错误/损坏则 fail closed | provider/app 仍负责实际捕获语义 schema/entity map/scene snapshot 与 companion identities，并将恢复出的 snapshot 应用到 typed ECS；host 不猜 companion binding 或 ECS component schema；具体 provider 的通用 ECS schema 自动采集和应用层布局注册仍未完成；journal append 写入失败会 poison handle 并尝试截断回可信前缀，若截断/同步失败则结果仍可能不确定，需重开恢复判定；反射发现/可选字段诊断丢弃、跨平台原生 replay 结果、目标平台一致性验证仍缺；端到端存档回滚及完整结构操作事务仍未完成 |

---

**M6 typed snapshot restore primitive（2026-10-23）**：`SceneInstancePersistence::restore_overrides` 已在 `prism_scene` 提供 ECS-free 的对称恢复：属性优先用 `PersistentId` 在当前 `PersistentEntityMap` 中重定位，缺失映射 fail closed；无 persistent identity 的旧属性只允许同 template GUID 按 local id 回退。结构操作保持有序 opaque payload，但因目标仍是 template-local ID，只允许同 template GUID 恢复；跨模板结构迁移明确报错。重复属性 identity 折叠和 `OverrideSet::validate_for_plan` 校验失败均 fail closed。`prism_scene` 全套验证为 160 unit + 1 doctest 通过（`CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-scene-restore-target -j 1 -p prism_scene --no-default-features --offline`）。该 primitive 不执行 typed component decoder、不写入 `SceneInstance` / ECS；provider 的应用层 layout 装配与 typed ECS apply、结构 identity migration、端到端 journal/provider 回滚仍未完成。

**M4 PRST 借用列视图（2026-12-30）**：`prism_scene` 新增 `TemplateView<'a>` 与 `decode_template_view`，对 header / archetype 表 / 列目录 / 行宽 / nested / dependency 段执行与 `decode_template` 完全等价的校验（magic、wire version、算术溢出、越界、限额、重复 id、列必须在 signature 内、层级环、依赖闭包），列载荷以 `&'a [u8]` 直接借用输入缓冲，不复制列数据；`PlanView` 与其同源，`decode_plan` / `decode_template` 均改为基于视图的薄封装（`to_plan()` / `to_template()` 物化），PRST v1/v2 兼容读取不变。`spawn_from_view` 消费视图，与 `spawn_plan` / `spawn_typed_plan` 共用同一事务核（Opaque 列守卫 → 保留实体 → 构造器 → 失败回滚 → 层级重连），Opaque 列与 entity-valued field 仍 fail closed 为 `TypedSpawnRequired` / `TypedFieldRemapRequired`，任何失败都不留半实例。验证：`CARGO_TARGET_DIR=/private/tmp/prism-t-scene CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 cargo test -p prism_scene --offline` → **171 unit + 1 doctest 全绿**（基线 160 unit，新增 11 项覆盖视图与 owned 逐字节等价、每个截断前缀 fail closed、坏版本/坏段 fail closed、`spawn_from_view` 与 `spawn_plan` 的实体与层级边一致、列载荷指针落在输入缓冲内而 owned 载荷不在其中）；`cargo check -p prism_scene --offline --no-default-features` 与 `cargo clippy -p prism_scene --offline --all-targets` 通过。边界：视图不含行宽切分，opaque 列到 typed ECS 组件仍需 app 注册 `RowLayout`；跨 crate runtime bridge 已于 2026-12-31 切到借用路径（映射载荷借用、压缩/迁移/非映射后端回退 owned 且回退计数可观察）；无 unsafe、无新增依赖。
**M4 借用视图的 typed 实例化（2026-12-30）**：`prism_scene` 新增 `spawn_typed_plan_view(&mut World, &PlanView<'_>, TypedSpawnPlan)` 与 `spawn_typed_from_view(&mut World, &TemplateView<'_>, TypedSpawnPlan)`，让调用方在**不物化** `InstantiationPlan`、不复制任何列载荷的前提下，直接以借用线格式 + 自有 typed 构造器生成实例。两条入口都先跑与 owned 路径完全相同的结构校验（`PlanView::validate` / `TemplateView::validate`），再共用同一事务核 `spawn_locals_core`（预留整段实体 → 构造器 → 层级重连 → 任一构造器返回 `TypedSpawnError` 即回滚全部已预留实体），因此失败后不会留下半实例；opaque 列与 entity-valued 字节槽仍 fail closed 为 `TypedSpawnRequired`/`TypedFieldRemapRequired`。验证：`cargo test -p prism_scene --offline` → **179 unit + 1 doctest 全绿**（基线 171，新增 8 项覆盖：借用视图与 owned typed 计划的实体/层级/组件值一致、借用模板视图与借用计划视图一致、opaque 列被拒且世界实体数不变、损坏视图被拒、第二个构造器失败后 `World::entity_count` 回到初值、空视图不生成实体、`despawn_instance` 回收数量正确）；`cargo fmt -p prism_scene -- --check` 与 `cargo clippy -p prism_scene --all-targets --no-deps` 零告警。边界：调用方仍须为每个 local 提供构造器（缺一即 `TypedLocalsMismatch`），opaque 列到 typed 组件的通用物化器仍不在本 crate 内；跨 crate runtime bridge 已于 2026-12-31 切到借用路径。
**M4 跨 crate 借用桥接（2026-12-31，SHIPPED）**：`prism_world_runtime` 的 `scene_templates` 路径不再一律解码到 owned columns。新增 `with_scene_template_body(manifest, overlays, route, migrations, &mut stats, visit)` 与 `load_scene_template_report(...) -> SceneTemplateLoad{template, stats}`：当容器交出 `CellPayload::Mapped`（raw entry 或恒等窗口块压缩）且 `metadata.schema == SCENE_TEMPLATE_SCHEMA` 时，直接把 `payload.as_bytes()` 交给 `decode_template_view`，产出 `SceneTemplateBody::Borrowed(&TemplateView)`；schema 更低（需语义迁移）→ `Owned` + `migration_fallbacks`，`CellPayload::Shared`（真解码过的压缩 chunk）→ `Owned` + `compressed_fallbacks`，无映射后端 → `Owned` + `memory_fallbacks`。每次成功加载恰好记入四类之一，故不存在静默 owned。生命周期不靠 unsafe：`CellPayload::as_bytes` 是借用接口，映射自引用由容器内 `Arc` 维持，桥接层无法把 `&[u8]` 提升成 `'static`，因此用闭包作用域 `visit: FnOnce(SceneTemplateBody<'_>) -> Result<R, E>` 把借用限制在一次加载调用内，跨调用持有只能 `into_owned()`；crate 已有 `#![forbid(unsafe_code)]` 兜底。校验一条不少（11 条，两条路径共用 `verify_routed_identity`）：kind → schema 范围 → `entry_info` 预算（取字节之前）→ `entry_payload` 的 blake3 → `payload.len() == raw_len` → 解码器 magic/version/尾随字节 + `validate()` 全量语义 → `PayloadSchemaMismatch` → `GuidMismatch` → 依赖闭包 → 迁移。既有 5/6 参 `load_scene_template[_with_migrations]` 签名未改，内部走同一核心。证据（`pkg/prism_world_runtime/text/unit/scene_template_mmap_borrow.rs`，真 mmap 容器：`ChunkPlanner` + `finish_with_chunk_compression(Codec::Raw)` 写临时 `.prism` 后 `from_mmap_file`）：`borrowed_hits == 1`、三项 fallback 全 0、`is_zero_copy()`；`span.base % 4096 == 0` 且 `span.contains(column_ptr)`，列指针相对 `span.start()` 的偏移正好等于该列 blob 在 payload 内的 `windows(..).position(..)`；同容器二次加载得同一指针（owned API 则多一次拷贝）；`view.plan.to_plan() == owned.template.plan`、列字节逐位相同、按 8 字节行解出 `[11, 22]` 相同；`Codec::Deflate` chunk 命中 `compressed_fallbacks == 1`、schema 1 配 v1→v2 迁移命中 `migration_fallbacks == 1` 且 `last_mapped_span.is_some()`。另 6 项（`text/unit/scene_template_borrow.rs`）覆盖 memory 后端 `memory_fallbacks == 1`、kind/schema/预算/依赖/GUID 五种损坏各自显式报错且 stats 不被写脏、`b"NOPE"`/截断/空载荷 fail-closed。验证：`cargo test -p prism_world_runtime --offline` → 205（不变）；`--features tasks` 224（不变）；`--features asset_container_mmap` 218 lib + 5 集成（不变）；`--features scene_templates` 240；`--features asset_container_mmap,scene_templates` 250 lib + 5 集成（跑满 10 个新测试）；`cargo fmt -p prism_world_runtime -- --check` 干净。边界：`SceneTemplateCache` 槽仍存 owned `SceneTemplate`（跨调用状态，借用无法存活），收益是每次加载少一次载荷 Vec 拷贝与一次列拷贝；迁移路径必须 owned（`SchemaMigration` 契约改的就是 owned 模板），未做零拷贝迁移视图。

## 23. 诚实边界与风险

直陈局限，不粉饰；每条给缓解。

| 边界/风险 | 说明 | 缓解 |
|---|---|---|
| 二进制包不可逐行 diff | 稳定列二进制对 VCS 不友好，难人工 review | 提供文本化 dump 工具 + 结构化 diff 工具；协作粒度靠单文件包 + override 稀疏（改一处只动一处） |
| 整模板合并局限 | 两人同时改同一模板的不同实体仍可能冲突 | 鼓励嵌套拆分（小 prefab 组合），冲突面缩到单实体；提供三方合并辅助（基于稳定字段 id） |
| 孤儿 override | 基体删了某实体，实例/存档仍对它有 override | 读取时软降级丢弃 + 诊断告警（§17 `orphan_overrides`）；编辑器提示作者清理 |
| 物化抖动 | proxy 在升降级边界反复物化 | 迟滞阈值 + 预算节流（§18.5）；世界基座调度兜底 |
| 作者手搓百万不现实 | 大世界靠人手摆百万实体不可行 | 程序化散布节点（scatter node）在模板内声明「规则 + 种子」，烘焙期展开为 proxy 列，确定且稀疏存储（非 AI，纯规则） |
| 预合成与运行时 override 的张力 | 预合成快但失去运行期灵活；全运行时灵活但慢 | 二者共存：纯属性走预合成、结构/动态走运行时（§7.4、§20.2 `override_runtime`） |
| 无 GPU 实测 | 本设计数字均为 target | §25 基准即规格，编码期以真机校准 |

---

## 24. AAA 高级功能增补

在三层核心模型（§5–§23）之上，增补大世界 / 协作 / 品质所需的进阶能力。全部为经典数据结构 + 确定性算法，**无 AI/ML**、**不依赖 Bevy**、不复制任何引擎源码；均走 feature/档位门控（多数在 `editor`/`determinism`/`persist` 下），默认不付费，启用后仍服从「scene 是单一真相、override delta 是唯一持久可写、其余皆可弃派生」三原则。

### 24.1 预制体接口与暴露参数（prefab interface / exposed params）

prefab 不应是黑盒：模板可声明一组**暴露参数**（exposed parameters）作为「实例化契约」，调用方只填这组参数，内部结构被封装（借 Houdini HDA 暴露参数 / Godot `@export` / UE spawn-time 暴露形态，纯数据非脚本）。

```text
PrefabInterface {
  params: [ { name, 类型, 默认值, 取值域/约束, 作用的内部字段路径集 } ],
  slots:  [ { name, 期望 prefab 契约 } ],   // 可插拔子 prefab 挂点
  events: [ 具名生命周期钩子(数据声明,非回调代码) ],
}
```

- **一处改、多处生效**：一个暴露参数可驱动多个内部字段（如「色调」同时改材质参数、灯光色、粒子色），映射在模板声明，实例化期一次性展开为具体 override。
- **类型化与可发现**：参数带类型/取值域/默认，编辑器自动生成检视面板（§7.4），错误即诊断（§19.6）。
- **封装边界**：未暴露的内部结构不进实例化契约，重构内部不破坏调用方——prefab 有了稳定「公开 API」。

### 24.2 构造式参数化预制体（construction prefab，确定性烘焙生成）

某些 prefab 的结构**由参数确定性生成**（如「n 层楼梯」「长度 L 的栅栏」「半径 r 的环形布阵」）。用数据驱动的构造图（construction graph）在**烘焙期/实例化期确定性展开**，无运行时脚本（借 UE construction script 的「参数→结构」形态，但以确定性数据流图落地，非命令式脚本）：

```text
参数(§24.1) → 构造图(重复/阵列/沿样条分布/条件节点,确定性) → 展开为实体子树模板
  ⇒ 同参数同结构(§14 确定性),可缓存,可增量重算(改参数只重展开受影响子树)
```

构造结果是派生的实例化计划（§8.1），非平行真相；作者对展开结果的手改仍是 override delta（§7），重展开时按 `PersistentId` 保全（§13.2）。

### 24.3 程序化散布节点与规则库（scatter node）

模板内声明「在体积 / 样条 / 地表上按密度 + 种子散布某 prefab」，烘焙期**确定性**展开为 proxy 列（§11 Tier C、§23），作者只维护规则不手摆实例（借 UE PCG 的「规则 + 点云」形态，纯算法）。

- **可组合规则库**：密度图 × 样条引导 × 排除体积 × 坡度/高度/曲率约束 × 其他散布层互斥，多规则叠加，烘焙期确定性求值（接 world §14/§15）。
- **散布即 scene 节点**：scatter 节点是 scene 模板的一等节点，被 world 流送基座消费为 Tier C proxy，不进 ECS 除非物化（§11.2）。
- **确定性**：`seed + 空间锚点 + 规则版本`（§14）⇒ 可复现、可增量（改一条规则只重散受影响分块）。

### 24.4 嵌套变体继承与菱形消歧（diamond resolution）

变体即薄模板（§9.2），prefab 可多层继承（基体 → 变体 → 变体的变体）。多重继承时的**菱形依赖**（A 同时经 B、C 继承自 D）用确定性线性化消歧：

- **C3 式线性化**：对继承 DAG 做确定性拓扑线性化（borrow C3/MRO 形态），得唯一覆盖顺序，override 按此序叠加，结果与声明顺序无关、跨机一致。
- **冲突可诊断**：同一字段被多条继承路径以不同值覆盖时，按线性序取胜者并发诊断（§19.6），编辑器可视化覆盖来源链（§7.4）。
- **深继承性能**：烘焙期预合成（§7.5）把继承链压平为单层实例化计划，运行时无链式查找开销（§8）。

### 24.5 预制体 LOD 链与多分辨率（prefab LOD chain）

同一 prefab 可声明多分辨率表示（全细节 / 中 / 远 / impostor），作为「内容侧 LOD」与 world 的流送/HLOD（world §10/§25.1）对接：

- 模板声明 `lod_chain: [ { 表示, 屏幕误差阈值 } ]`，实例化时按当前细节需求选表示，连续切换 + dither（禁 pop，world §1）。
- 与虚拟几何（world §25.1）互补：虚拟几何管单网格内部连续簇 LOD，prefab LOD 链管「整 prefab 换表示」（如建筑换 impostor）。
- LOD 表示是 soft 引用的资产变体，缺失软降级到最近可用级（§6）。

### 24.6 稳定子对象寻址与跨场景软引用（stable addressing）

实例内任意子实体/子资产可被**稳定路径**寻址（借 UE soft object path / Unity property path 形态）：

```text
SubPath = SceneInstanceId · [具名节点段…] · 字段路径     // 跨会话稳定
解析: 经 PersistentId(§6.2) 锚定,延迟解析,目标未加载则软降级(§6.3)
```

- **跨场景链接**：实例字段可软引用另一场景的具名子对象（任务目标、传送点、序列轨道绑定 §24.13），两侧加载时序无关，先到先挂、后到补联（§12.3 接缝一致性）。
- **稳定锚点**：寻址经 `PersistentId` 而非易变 Entity，热重载 / 重实例化后自动重连（§13、§16）。

### 24.7 引用完整性与级联策略（cascade / nullify）

跨对象引用需要「删除语义」防悬垂（borrow 数据库外键 ON DELETE 形态）：

| 策略 | 语义 | 典型 |
|---|---|---|
| `nullify` | 被引用对象删除 → 引用置空 + 诊断 | 弱引用（UI 指向、可选目标） |
| `cascade` | 被引用对象删除 → 引用方一并删除 | 强组合（挂件随宿主销毁） |
| `restrict` | 存在引用则禁止删除（或转孤儿待处理） | 关键依赖保护 |
| `orphan-keep` | 删除后引用变孤儿软引用，目标重现则重连 | 跨场景延迟链接（§24.6） |

策略在字段声明，编辑期安全重命名/删除按策略级联修复引用（§19.7），存档/多人同策略（§15、§16.4）。

### 24.8 三方合并与协作冲突消解（3-way merge / soft-lock）

OFPA 每对象文件化（§15、world §11.1）让多人并行编辑同一世界的不同对象天然无冲突；对**同一对象的并发编辑**，提供协作消解（borrow Git 三方合并 + 版本控制 checkout 形态）：

- **稀疏 override 三方合并**：override 是字段级稀疏记录（§7.2），合并以「基体 + 分支 A delta + 分支 B delta」三方按字段归并——不相交字段自动合并，同字段冲突按策略（LWW / 手动，接 world §11.3 CRDT）。
- **软锁 checkout**：可选对某对象/子树声明软锁（编辑意图广播），避免同字段冲突于发生前；软锁是协作提示非强制真相。
- **冲突可视化**：编辑器并排展示冲突字段的基值 / 双改值，一键择一或合并（§7.4）。

### 24.9 数据层 / Level Instance / Packed Level Actor 对称

- **数据层开关**：实例/节点打数据层标签（昼夜 / 剧情阶段 / 难度 / DLC），运行期按掩码启停可见与物化，不改模板（接 world §6.4 的图层代数 §25.5）。
- **打包 ⇄ 解包一键互转**：一组实体可「打包为可嵌套子场景」（Packed Level Actor），或「解包为可独立编辑的实例」（unpacked），协作粒度随意切换，borrow UE Level Instance / Godot 场景即预制体形态。

### 24.10 Prefab Stage 隔离编辑与一键 apply/revert

- **Prefab Stage**：在独立上下文（隔离世界）编辑 prefab 基体，所见即所得，保存后经热重载传播到所有实例（§13、`editor`）。
- **对称 apply/revert**：实例改动一键 `apply` 回基体（提升为模板级，影响所有实例），或一键 `revert` 还原到基体值（丢弃该实例 override），完全对称可逆（§7.5），是易用性天花板的一部分。

### 24.11 HLOD 代理分层（渲染侧接缝，驱动 world §10/§25.1）

远距离把一簇子场景声明为单个代理（合并网格 / impostor / 体素化壳），近距离换回真实例。本 crate 只提供「簇 → 代理资产 SoftHandle + 切换阈值 + 成员 PersistentId 列」的声明与 `HLODSwitch` 事件，代理资产由渲染侧离线烘焙，职责单向（§11.4）。物化穿透：进簇交互半径的单体按 §11.2 物化，其余走代理（world §10.3）。

### 24.12 分帧流式实例化与内容寻址去重

- **time-sliced spawn**：超大子场景实例化按 archetype 组切片跨帧完成，每帧只填预算内列块，整树就绪才一次性发 `SceneInstantiated`（不暴露半成品），消除加载卡顿（§12.3）。
- **内容寻址列去重 + 冷热分段**：全库相同列（相同网格引用 / 相同默认组件列）单份存储，热 / 冷列分段，降磁盘与常驻内存（§8.5）；典型库 > 40% 列可去重（§25）。

### 24.13 网络复制对称与序列（sequencer）绑定

- **复制即 override delta**：实体网络状态就是 override delta，与存档 / 作者 override 同形，一套语义覆盖单机 / 存档 / 多人（§16.4、world §12）。按簇 / 实例兴趣订阅，带宽正比于交互变化量。
- **序列绑定稳定**：过场 / 动画按 `PersistentId` 绑定 scene 实体轨道，实体热重载 / 重实例化后绑定经 id 自动重连（不经 Entity）；绑定由动画侧消费，本 crate 只保证 id 稳定（§6.2）。

### 24.14 场景查询与标签代数（scene query / tag algebra）

作者与 gameplay 需按语义检索场景内容，而非记硬编码路径：

```text
查询 = 标签集 ∩/∪/∖ + 空间谓词(半径/体积内) + 类型/组件谓词
  例: tag(敌人) ∩ tag(精英) ∖ tag(已死亡) ∩ within(警戒区体积)
```

- **标签即 scene 节点 tag**（非平行真相），查询在物化实体上走 `prism_ecs` 查询、在 proxy 上走空间索引（world §5）+ 标签位集，统一接口。
- **确定性结果序**：查询结果按稳定排序（空间 Morton + id tiebreak，§14），跨机一致，供存档 / 多人 / 回放复现（§15、§16.4）。
- gameplay 的 EQS 式环境查询、任务目标检索、编辑器批量选择全复用此代数。

---

## 25. 基准即规格：量化目标与验收门槛

沙盒无 GPU，以下为 design target，编码期以真机基准校准并作为里程碑门槛（§22）。CPU 侧可直接测，GPU 相关标注待测。

| 指标 | 目标 | 条件 |
|---|---|---|
| 纯属性 prefab（已预合成）实例化 | < 1µs/实体 | 列块 memcpy + 一次性 remap，热路径零反射 |
| 带结构 override 实例化 | < 3µs/实体 | 运行时施加结构 override |
| 100× 相同 prefab 并行实例化 | 近线性加速 | `prism_tasks` 分片，合并无锁 |
| 100× 相同 prefab 常驻内存 | < 单份 ×1.3 | COW 列共享，仅 override delta 独立 |
| 冷加载（mmap 零解析） | 零解析、仅页触发开销 | 依赖闭包并行预取 |
| proxy 单位常驻字节 | ≪ 一个 ECS 实体 | SoA 紧凑、无 archetype 元数据 |
| proxy → ECS 物化 | < 预算内一帧完成一批 | 迟滞防抖，不卡帧 |
| 热重载传播（1 模板 → N 实例） | O(受影响实例)，不整树重建 | 原地增量施加 |
| 存档 delta 体积 | 正比于玩家实际改动，非世界总量 | 稀疏 override delta |
| override 施加/还原 | O(delta 条目)，确定性序 | 稳定键排序重放 |
| 内容寻址列去重率 | 典型库 > 40% 列可去重 | 相同网格/默认组件列全库单份（§8.5） |
| 预测式预取命中 | 进范围前依赖闭包已就绪 | 速度/朝向驱动预取（§12.3） |
| HLOD 切换 | 无可见突变（阈值滞回） | 屏幕误差阈值 + 滞回（§11.4） |
| 网络 delta 带宽 | 正比于交互实体变化量 | 按簇/实例兴趣订阅（§16.4） |
| 分帧实例化卡顿 | 单帧实例化不超预算 | time-sliced 跨帧（§12.3） |

---

## 26. 测试与验证策略

- **对拍（确定性）**：固定模板 + 参数两次实例化，`LocalEntityId`/Entity 序/`PersistentId`/override 重放逐位一致；跨平台（x86/ARM）对拍（§14）。
- **override 保全**：改基体一字段 → 断言所有实例该字段更新、被 override 字段不变、未 override 字段 == 新基值（§13 单测）。
- **结构 diff**：模板增删实体后热重载 → 断言实例原地增量、句柄尽量不失效、孤儿 override 走软降级路径（§13.2、§23）。
- **COW 内存**：实例化 N 份相同 prefab，断言物理列块共享度与常驻内存满足 §25 目标。
- **性能基准**（`criterion` 类）：实例化/物化/热重载各一组基准，纳入 CI 回归门禁，退化即失败（§22、§25）；在当前实现阶段只能报告已存在 API 的 CPU 基准，不能把 design target 宣称为已达标。
- **序列化往返**：模板 bake → mmap 读 → 实例化，与朴素路径结果逐位对拍；跨 schema 版本迁移往返（§21.3）。
- **存档往返**：产生 delta → 存 → 读 → 叠回，断言世界状态逐位复现；孤儿/迁移软降级覆盖（§15.4）。
- **模糊/软降级**：喂损坏包/孤儿 override/缺依赖，断言只发诊断不 panic、不脏其余内容（§19.6）。
- **规模冒烟**：百万 proxy 常驻 + 交互区物化，断言内存/帧预算达标、物化不抖动（§25、§18.5）。

---

> 本文档为 `prism_scene` 的 clean-slate 设计稿（v0.4）。它确立 scene 为 Prism 作者态内容的单一逻辑真相，世界系统降级为架其上的流送/常驻/持久化基座；旧 `prism_world_system_design_zh.md`（仍依赖 Bevy、以 WorldDB 为平行真相）按本文契约演进为去 Bevy 多 crate 版本。所有性能数字为 design target，须以 §25 基准在真机校准。实现进度见 §27。

---

## 27. 实现进度（Implementation Progress）

**`pkg/prism_scene` 的 crate-local runtime contract 已完成并由测试覆盖**（`no_std + alloc`，`#![forbid(unsafe_code)]`，依赖 `prism_asset` + `prism_ecs`，不依赖任何 `bevy_*`）：

**Live reload 接缝**：`prism_world::SceneEcsHost::reload_cell` 使用 provider staging 构造完整新 cell；带持久化日志的 reload 会先重建 cell 对象状态，再于新 ECS 上调用 provider 的 typed replay。host 随后校验新 root/owned entities 和全部 residency binding，保全旧实例的稀疏 overrides、`PersistentId` 与 residency tier，原子切换所有权并回收旧实例。批量 API `reload_cells_atomic[_with_persistence]` 会按 sector 稳定排序，在全部 replacement 校验/持久化 replay 成功前不切换 ownership；持久化版本对整批使用同一 `AppendOnlyLog` 快照。world plan application 将连续的 `Reload` stream actions 合并为一次批处理，`SceneEcsHost` 与 durable plan application 都支持此保证；不支持批次的通用 host fail closed，不会静默逐 cell 降级。与 `Load`/`Unload` 交错的动作按原序分段，因此原子性仅覆盖一个连续 reload 批次，不覆盖整个 frame plan。回归覆盖批次成功及第二个 staging 失败时保留所有旧 cell。若 provider 返回完整但绑定目标缺失或 replacement 无效，host 会清理新 scene，旧 cell 继续可用；若 provider 在 staging 中途返回错误，provider 必须自行回收尚未交还给 host 的实体和外部副作用。provider 还必须将旧实例 override 实际 replay 到新 ECS 组件，host 只保留 metadata，无法解释 provider-owned component schema。`scene_templates` feature 已将 AssetEvent 原子快照接入 `SceneTemplateCache`，维护 reverse dependency closure；事件与快照存在缺失、重复或结构无效时整批 fail closed、不部分发布，并由 `WorldFrameCoordinator::apply_scene_template_assets` 返回 cache 计算出的完整失效闭包及 resident sector reload admission。`NestedSceneTreeRegistry` 可让应用显式登记 live tree ownership，之后对 `SceneTemplateApplyOutcome` 调用 `apply` 即批量重载命中树；registry 从 ECS root anchor 得到 root GUID 并维护 `GUID → tree IDs` 反向索引，使工作量与失效闭包中的匹配树相关而非全体登记数。失败保留所有候选旧树和 pending invalidation，provider 内容可用后用 `retry_pending` 重试；无当前 owner 命中的失效保留为 pending，供之后注册后显式重试。ID 在 replacement 后保持不变，unregister 移交所有权，despawn 负责 ECS teardown。注册仍需 spawn owner 显式纳入 per-world registry，coordinator 不可推断任意应用/provider 私有所有权，也未与 world cell ownership batch 合成为总事务。`reload_invalidated_nested_trees` 对候选批次先完整 staging 后才退休旧树，失败清理候选并按原序返还旧树，且 `NestedSpawnLimits::max_instances` 对整批候选总量生效。provider/ECS observer/外部资源副作用不在通用回滚域。完整热重载仍缺少跨 cell+tree 统一事务、通用 typed component/schema migration，以及稳定 Entity 原地增量更新。

**统一重载事务（2026-12-30 追加，SHIPPED）**：`prism_world` 新增 `scene_transaction` 模块，补上上文「未与 world cell ownership batch 合成」的缺口。`SceneEcsHost::reload_cells_and_trees_atomic`（便捷入口 `reload_pending_cells_and_trees_atomic`）接受 cell 批次 + 由失效闭包命中的 `SceneTreeKey` 候选，按四阶段执行：①校验（候选排序去重，必须已登记、root anchor 存活、`SceneInstance::template` 与 key 一致，重复/未登记/锚点缺失/模板不匹配在此拒绝，cell 侧尚未 staging）→ ②cell staging（`SectorId` 升序，持久化路径对整批共用同一 `AppendOnlyLog` 快照；任一 sector 失败即逆序回收已 staged replacement）→ ③tree staging（复用 `reload_invalidated_nested_trees`：先完整 staging 全部候选再退休旧树，失败按原序恢复全部旧树并丢弃 cell 侧 staging）→ ④单点提交（`SceneTreeLedger` 先切换树所有权、`GUID → tree IDs` 反向索引与 pending 闭包，再一次性切换 cell ownership，两步均不可失败）。cell 按 `SectorId`、树按 `(StableGuid, tree id)` 稳定排序，提交顺序与失败点与入参顺序无关。任一失败路径都保留全部旧 cell、旧树与 pending invalidation，`World::entity_count` 不变，因此不存在半提交。`SceneTreeLedger` 承载树所有权与 pending 闭包，既有的 `reload_cells_atomic[_with_persistence]` 与 `reload_invalidated_nested_trees` 行为不变（无破坏性变更）。**stage-without-retire 原语已落地（SHIPPED）**：`prism_scene` 新增 `stage_nested_tree` / `stage_nested_replacement` 与 `NestedTreeStage`——stage 构造完整新树但不触碰任何旧树，`commit` 是唯一且不可失败的退休点，`discard` 只销毁候选、前代原样可用，未处置的 stage 由进程级计数器 `abandoned_nested_stage_leaks` 记为可检测泄漏而非静默丢失（`Drop` 无法访问 `World`，故不做隐式回收）。`replace_nested_typed` 与 `reload_invalidated_nested_trees` 已改为内部复用该原语，公开签名与错误取值不变；批处理仍是「先全部 stage、再全部 commit」两段式，因为单棵树 `commit` 不可撤销——stage 阶段失败可回收，commit 阶段不会失败。可执行证据见 `pkg/prism_scene/text/unit/nested_stage.rs`：stage 期间旧树逐实体存活且仍可解析（含在 `replay_instance_overrides` 内重入 `World` 的观察）、`discard` 后 `World::entity_count` 复原、`commit` 后旧实体全部消失、两个交错 stage 互不影响。残留边界已消除（2026-12-30，SHIPPED）：`pkg/prism_world/src/scene_transaction.rs` 已改为四阶段——校验 → cell staging → **加性** tree staging（逐棵 `stage_nested_replacement`，旧树零实体变动）→ 单点发布（先一次性切换 cell ownership，再按 key 升序逐棵 `NestedTreeStage::commit` 安装新树并退休旧树，最后清 pending 闭包），两步都不可失败。因此唯一可观察的中间态是「新 cell + 旧树（仍可解析）」：释放实体是整个事务里唯一不可逆的一步，先退休旧树会留下指向已释放实体的 cell ownership（真实悬垂），故把它放在最后。破坏性变更：`StagedTreeBatch::commit` 拆成 `publish(self, &mut World, &mut SceneTreeLedger)` 与 `discard(self, &mut World, &mut SceneTreeLedger)`，批次标 `#[must_use]`。证据见 `pkg/prism_world/text/unit/scene_transaction.rs`：provider 回调内 3 次观测旧树 `watched_alive == watched_total == 6`、发布后旧树 6 实体全消失、两例失败路径后旧树全存活且 pending 不变、成功 3 轮 + 失败 1 轮后 `abandoned_nested_stage_leaks()` 增量恒为 `(0, 0)`。**级联刷新（2026-12-30 追加，SHIPPED）**：`prism_scene::nested_cascade` 补齐实例级增量刷新——`ResolvedTemplate` 把描述符查找、`SceneTemplate::validate()`、locals/列布局、嵌套解析与 dependency 闭包做成按身份复用的 `Arc` 产物（3 个唯一身份只读 3 次 provider，二次 `resolve` 为 `Arc::ptr_eq`），`NestedResolver` 记忆化并在失败时清空 memo；`InstanceVariant`/`variant_targets` 按「live 实例状态是否偏离」选出目标树，`refresh_cascade_trees` 采用「预检 → 全 stage → 全 commit」，批量发布点仍是整批 stage 之后，失败逆序 `discard` 并按原序返还旧树。三级判定：`Instance`（复用产物，只重建偏离树）、`Descriptor`（该身份重新 `resolve`，调用方计算失效闭包）、`Identity`（换变体＝换薄模板，不可原地替换，stage 前 `TemplateIdentityMismatch`）。证据见 `pkg/prism_scene/text/unit/nested_cascade.rs`：改写 tree1 后 `variant_targets == [1]`、未受影响两棵树 `(Entity, Marker, SceneInstance)` 快照逐位相等、第 2 棵构造器失败时 `entity_count` 仍 18 且旧句柄可回收、9 实例对 `max_instances=8` 与 `max_depth=1` 均在 stage 前 fail-closed。仍未覆盖：每实例的 `InstantiationPlan::validate()` 仍逐次执行（`SpawnContext` 只由 `instantiate.rs` 私有核构造），以及失效闭包传播由调用方计算。详见 `pkg/prism_world/docs/scene_unified_reload_transaction_zh.md`。

**`pkg/prism_scene_bake` 是有限 source-bake compiler**（std 工具 crate，不依赖 Bevy）：PRSA v1 codec 接受调用方提供的稳定组件 ID、固定 canonical row 宽度及显式实体引用偏移；按 archetype signature 与 local ID 确定性分组，校验 dense local、引用、层级、名称和实体/列/元数据资源预算，生成 `SceneTemplate` 或当前 PRST v2 bytes。列组装阶段按 component ID 对每实体的 row 引用做一次排序并缓存与 archetype signature 对齐的引用列表，随后每列/每实体 O(1) 取 row，避免对宽 archetype 重复线性搜索和复制 row payload。asset-build CLI 的 `EditableSceneCooker` 已注册该格式，能将保存的 PRSA editable payload 经标准 cook DAG/DDC/CAS/manifest 流程产出 PRST artifact。runtime bridge 通过 `prism_world_runtime` 的 `scene_templates` feature，从 runtime manifest 路由 kind/schema，再经挂载的 container overlay（可使用 mmap container reader）读取有界 payload，解码后核对模板 GUID 与硬/可选依赖闭包；2026-12-31 起该 bridge 对 raw/恒等窗口映射载荷直接把容器借用字节交给 `decode_template_view`（`SceneTemplateBody::Borrowed`），列指针落在页对齐映射窗口内，同容器二次加载得同一指针；压缩 chunk、低 schema 迁移与非映射后端回退 owned 并分别计入 `compressed_fallbacks`/`migration_fallbacks`/`memory_fallbacks`，故映射路径的端到端列零拷贝成立，回退路径仍是一次列拷贝。通用迁移执行核和 v1→v2 身份迁移已实现，但仍不解析编辑器/反射对象、不提供组件语义转换；CLI cooker 有独立单测，完整链路验证见下方记录。

| 模块 | 覆盖章节 | 内容 |
|---|---|---|
| `identity` | §6 | `LocalEntityId`（基段 / 保留段）、`NameTable`（`BTreeMap`，确定性迭代序）、`PersistentId`（FNV-1a-128 确定性派生）、`PersistentIdBuilder` |
| `instance` | §5.2 | `SceneInstance` 根锚组件（`impl Component`，可挂 ECS 实体；COW override）；通过实例 remap 提供属性事务 replay，并隐藏结构删除 tombstone |
| `layers` | §7.3 | `compose_layers`：变体 override 层自底向上重放（上层覆盖下层同键、结构操作按层序、重复结构操作结构化报错且不重复重放、实体/组件删除后的孤儿 override 回收 + 报告） |
| `residency` | §11.1 | `ResidencyTier`（Interactive / Streamed / Proxy）、`ResidencyPlan`（按 `LocalEntityId` 标注，缺省 Interactive、确定性迭代） |
| `path` | §7.1 | `FieldPath` / `FieldSegment`，点号文本解析、规范化与往返 |
| `plan` | §8.1 | `InstantiationPlan`（bake→runtime 契约）、`ArchetypeGroup`、`Column`（`Arc<[u8]>` COW 共享 SoA blob）、`FieldSlot`、`PlanError` + `validate()` 结构化校验；每个 group 强制 signature 与 payload columns 一一对应且按 canonical component 顺序排列 |
| `overrides` | §7 | `ComponentTypeId`、`OverrideValue`（序列化态）、`PropertyOverride`、`StructuralOp`、`ArchetypeSignature`、`OverrideSet`（唯一键 `(target, component, path)` 去重、后写覆盖前写、实体/组件删除孤儿回收）；`validate_for_template(entity_count)` / `validate_for_template_with_hierarchy` / `validate_for_plan(&InstantiationPlan)` / `OverrideError` 对属性 target、连续 reserved local、顺序父链、层级悬空、RemoveEntity、Add/RemoveComponent 目标及重复操作做无 panic 结构校验；plan 入口按 base/新增 archetype signature 维护组件状态，拒绝对已存在组件 Add 或对不存在组件 Remove |
| `remap` | §6.1 | `RemapTable`（基段 + 保留段两段稠密映射，O(1) 查、拒绝间隙） |
| `template` | §5.1、§9、§21 | `SceneTemplate`（含内容 schema、`plan: InstantiationPlan` + `tiers: ResidencyPlan`）、`NestedSlot`（嵌套实例槽）、显式 `validate()` 与 fallible `try_new`/`try_empty` 资产发布入口；`template_codec` 写 PRST v2、兼容读 v1，并执行严格资源限额与解码后完整校验 |
| `schema` | §21.3、M6 | `SchemaMigrationRegistry` 对有效模板执行有界、只向前的逐步 schema 转换；runtime loader 可注入应用注册表；内置 v1→v2 身份迁移，不解释 opaque component bytes |
| `instantiate` | §8.2、§21.2 | `spawn_plan`/`spawn_typed_plan`/`despawn_instance`；批量预留、确定性 remap、rooted `LocalEntityId(0)` 层级校验、`ChildOf` 重连、typed Bundle/受限 `SpawnContext` constructor（仅当前 owner 可 materialize、拒绝动态环）、返回错误时回收实例自有实体、base/reserved 实体回收、防止外部子实体级联删除，以及经过 root/stale 校验的 `SceneSpawn::attach_instance` anchor 接线 |
| `materialize` | §8.1、§8.2 M1 | `MaterializerRegistry` 按 `ComponentTypeId` 确定性注册安全 decoder；逐列校验 row layout/长度，逐 slot 校验 bounds/重复项/目标 local，解码后通过 `World::insert_reflect` 写入 reserved entity；完整 decode 阶段失败会回收本次实体，禁止静默丢 payload；`MaterializeLimits` 在 reservation/decode 前 checked 约束 entity/column/row/blob 预算 |
| `property_apply` | §7、§8.2 M1 | 独立提供 `World::get_reflect_mut` + reflect path 的精确类型标量/字符串应用，并标记 ECS changed；同一 component 的批量 replay 先 clone/预演后一次提交，保证后项失败不留下部分写入；opaque `Bytes` 与数值强制转换明确返回类型错误，结构操作走 registry replay。 |
| `nested_runtime` | §9、M3a/M3b（`materialize` feature） | `spawn_nested_typed` 仅接受 typed constructors；按 `NestedSpawnLimits` 限制递归和实例数，检测 active GUID cycle，所有子树由 `SceneTreeSpawn` 持有并在失败时反向 teardown；子根挂到父实例 slot 的 mapped entity；`replace_nested_typed` 在旧树仍存活时 staging 完整候选树，按 slot/template identity 匹配节点并调用 provider 的 typed instance-override replay，保留匹配节点的 override metadata、`PersistentId` 与 tier，全部成功后才 teardown 旧树；失败返回仍有效的旧树所有权供 retry/cleanup。`reload_invalidated_nested_trees` 将传入上限作为整个候选批次的实例预算，所有候选完成后统一退休旧树，失败清理候选并保留旧树。旧 sibling 匹配按 key 建索引，复杂度由每节点线性扫描降为总计 O(n log n)。 |

| `override_replay` | §7、§8.2 M2 | `replay_overrides` 通过 `SceneSpawn` remap 解析属性目标；`replay_overrides_with_registry` 先 decode/preflight，再原子提交 Add/RemoveEntity、Add/RemoveComponent 与属性，更新 reserved remap 和删除 tombstone；失败路径回滚已创建实体、关系和组件。 |
| `runtime` / `streaming` | §8.2、§11、§12 | `spawn_scene` 提供属性兼容入口；`spawn_scene_with_registry` 将模板校验、plan-aware override 校验、typed spawn、root anchor、结构/属性 replay 和失败清理合并为一个事务；`ResidencyScheduler` 以 `PersistentId` 稳定排序并按实体/字节预算分帧 admission。 |
| `cost` / `persistence` / `reload` | §8、§14–§15 | `ScenePlanCost` 提供不解码 payload 的确定性成本计数；`PersistentEntityMap` 与 `SceneInstancePersistence` 捕获稀疏 delta；`SceneReloadPlan` 以 persistent id 优先、local id fallback 生成模板 delta、结构状态和孤儿诊断。reload diff 先建 local→group 索引，并对每个旧/新 archetype-group 对最多比较一次，避免逐实体线性扫描与重复比较整列 payload。 |

验证：`cargo test -p prism_scene --offline -- --test-threads=1` → **135 unit + 1 doctest 全绿**；`cargo check -p prism_scene --offline --no-default-features` 通过；目标 crate `pkg/prism_scene` `cargo clippy --offline --all-targets --no-deps -- -D warnings` 通过。plan/template/manifest codec 覆盖严格截断、稀疏大计数、尾随字节、magic/version、wire 资源预算、unsorted/duplicate signature、column/signature 不一致和 entity count mismatch；override validator/replay 覆盖连续 reserved local、层级悬空、组件孤儿、结构事务与跨层结构冲突；materialize 覆盖多行列物化、FieldSlot remap、缺注册和 decoder 失败回滚；persistence/reload 覆盖 persistent-id remap 与孤儿诊断；runtime 覆盖 registry 结构 + 属性事务。

**职责边界与不变量**：`OverrideSet::validate_for_plan` 使用完整 `InstantiationPlan` 维护 base/新增 archetype 的组件状态机；同一组件的合法逆操作按顺序生效，重复或非法状态转移被拒绝。`compose_layers` 报告跨层结构冲突并保留确定性首个操作，调用方必须把诊断视为组合结果的一部分。`property_apply` 只接受精确反射类型，结构 payload 必须由应用注册 typed decoder；本 crate 不 reinterpret opaque bytes、不捕获 decoder/constructor panic，也不回滚 ECS observer、changed tick 或外部副作用。plan codec 固定 PRSP v1；template codec 写 PRST v2 并兼容读取 v1（v1 隐含 content schema 1），PMNF 容器固定其独立 wire version。schema registry 对有效模板做有界、向前迁移，但内置 1→2 不转换 payload；具体字段/组件语义转换仍须 schema owner 注册，不能宣称完整迁移能力。PRSA source payload 已接入 CLI DAG/CAS/manifest，但只覆盖显式 canonical row 输入，不提供 editor/reflect authoring import。MANIFEST v4 增加 artifact kind 路由字段，仍兼容读取 v2/v3（旧版本 kind 默认为 0）；runtime scene bridge 可从已发布 package 读取 owned template；`prism_scene` 内的借用列视图（`decode_template_view`、`TemplateView::to_template`、`spawn_from_view`）已让 PRST 列解码变成零分配借用，跨 crate 的 mmap 列零拷贝接入也于 2026-12-31 随 runtime bridge 借用路径落地（映射载荷借用、其余回退并计数）；视图到 typed ECS 的 opaque 列物化仍未实现。空间索引、proxy⇄ECS 执行和 GPU 上传仍由上层 crate 实现并消费这些数据，不在 `prism_scene` 内复制一份平行真相源。reload diff 已避免逐实体扫描 archetype groups：构建一次 local 索引，对重复 group 配对缓存比较结果。2026-12-31 起新增行级 diff（`row_diff`，SHIPPED）：行宽由调用方用物化器注册时的同一份 `RowLayout` 声明（wire 列目录本就没有行宽字段，故不新增 ABI），行身份是 `LocalEntityId` 而非列内下标，摘要为双通道 FNV-1a-128（零新依赖、确定性、长度先混入），只把「变化行/新增行/删除行」交给调用方重写。保守性方向单向：行级脏集合 ⊆ 整组策略脏集合且 `needs_rewrite()` 的组满足 `changed ∪ added == next_locals`；缺行宽/行宽非法/列不规整/组不规整/行数变化/local 集合变化六类显式整组回退并按 `(kind, component)` 计数，故「漏标」在结构上不可能。边界：不往嵌套实例下钻（粒度是模板）、不解码不给字节级补丁、摘要非密码学（抗偶然碰撞不抗构造）。跨整树的增量 ECS reload 应在提供行级版本/变更元数据和回滚安全边界后实施；当前 reload plan 本身不是 live-world 原子 apply。
**M5 scheduler commit contract**：`ResidencyScheduler::commit_batch` 只接受 caller 已成功执行的 world-side transitions；它先校验 batch 内 instance ID 唯一且每个 action 的 `from` 与当前 committed tier 一致，再全批提交，否则 scheduler state 不变。真实 ECS/proxy 变换仍由应用/世界执行层完成，scheduler 不谎报执行成功。
**M5 CPU proxy registry 与 residency bridge**：feature `proxy_host` 下 `ProxyCellHost` 管理 stream cell 与 CPU proxy generation 的 prepare/host/commit；feature `residency_proxy_host` 提供独立的 `ResidencyProxySceneHost`，装饰 feature `scene_host` 启用的 `prism_world::SceneHost`，按明确绑定将 Tier C proxy visibility 与 provider typed transition 接合。identity 映射存于长期存活的 `ProxyRegistry`，不存于每次 coordinator 调用创建的 decorator；same-sector replacement 会在 host commit 前检查绑定的 proxy 均存在，并将旧 generation 已提交的 disabled bit 迁移到新 generation。单次 transition 先校验绑定、proxy 状态，再调用 ECS provider，成功后才更新 proxy registry；失败保留当前 proxy 状态。批次沿用稳定顺序和成功前缀语义。该桥接不提供 ECS/proxy/provider side effect 的全局回滚，也不自动推导内容 ID 映射或提交 GPU queue。
**M5 ECS transition contract**：`SceneHost::transition_residency` 与 `SceneEcsProvider::transition_residency` 传递完整 `(from, to)` 状态，不再把 `ResidencyAction` 压扁成无状态的 promote/demote；因此 provider 可以区分 Tier C→A、Tier C→B、Tier B→A 及其逆向/直达路径。该 contract 不伪造 provider-owned ECS 组件迁移已完成。
**M5 execution/result commit contract**：`WorldRuntime::apply_plan_with_records` 在任何 stream/host 工作前验证 residency action 与 caller records 的唯一性及 source state；每个 transition 只有在 host 成功后才更新 caller record 的 committed tier 和 transition frame。后续 transition 失败时保留已成功前缀，未把 provider side effects 宣称为可回滚的全批事务。
**M5 residency batch execution contract**：`SceneHost::transition_residency_batch` 接收已排序的 `(id, from, to)` slice；默认实现保持逐 action 语义，`SceneEcsHost` 在调用 provider 前先解析整批 ECS targets，并允许 `SceneEcsProvider::transition_residency_batch` 执行 provider-owned 批量物化。失败结果携带已完成前缀，records 只提交该前缀；target 解析失败在 provider side effect 前 fail-closed。该 contract 不等价于跨 proxy/ECS/GPU/persistence 的全局事务。
**2026-10-23 M5 persistent residency→proxy binding 与 Tier C visibility bridge 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-world-proxy-binding-target -j 1 -p prism_world_gpu --lib --offline` → **141 项通过**；`... cargo test ... -p prism_world_runtime --features residency_proxy_host --lib --offline` → **211 项通过**。覆盖 stable u64→(sector, proxy_id) binding 跨短生命周期 decorator 重用、same-sector replacement 继承 committed disabled bit 并拒绝丢失绑定 proxy、eviction 清理绑定、typed host failure 不提前更新 proxy visibility、batch 成功前缀。尚未验证真实 GPU frame upload/readback，也未实现任意 ECS provider 的通用 materialization policy、override delta persistence 或跨系统回滚。
**M6 scene snapshot codec contract**：`prism_scene::encode_persistence` / `decode_persistence` 使用独立 PRSI v1 wire header，按 canonical little-endian 编码 `SceneInstancePersistence` 的 instance id、persistent/local entity identity、field path、property value 与 structural operations；解码在计数、路径、字符串、archetype component 和 payload 预算内完成，并拒绝截断、尾随字节、非法 tag 与非有限浮点。它只编码 ECS-free scene snapshot，不替代 `prism_world_persist` 的有序 world transaction log。
`apply_scene_plan_with_records` 与 `apply_scene_plan_durable_with_records` 已把同一语义接到 `SceneEcsHost` 的普通/日志持久化执行路径；因此真实 typed provider transition 成功后，caller records 才会前进。

**2026-10-23 M4 runtime bridge 验证**：`cargo test -p prism_asset_container --offline` → **88 unit + 30 integration 测试全绿**（含 v2/v3 manifest wire compatibility fixture）；`cargo test -p prism_world_runtime --features scene_templates --lib scene_template_provider --offline` → **3 tests 全绿**；`cargo test -p prism_asset_build_cli --test scene_runtime_roundtrip --offline` → **1 test 全绿**；`cargo test -p prism_asset_build_core --offline` → **全套测试与 doctest 全绿**。端到端测试覆盖保存 PRSA → CLI editable cook/DDC/CAS → package/manifest v4 → mmap container reader → runtime loader，并检查冷/热 package payload 一致。未运行全 workspace 测试、性能基准或 mmap scene 零拷贝测试。

**2026-10-23 nested invalidation batch budget 验证**：`cargo test --target-dir /private/tmp/prism-scene-next-target -p prism_scene --no-default-features nested_runtime::tests` → **6 项全绿**，覆盖空失效集、命中/未命中选择、批次 staging 失败、跨候选总实例预算及单树 replacement 保旧。

**2026-10-23 template outcome → nested-tree 执行验证**：`cargo test --target-dir /private/tmp/prism-template-outcome-target -j 1 -p prism_world_runtime --features scene_templates --lib scene_template_provider::tests::committed_template_outcome_reloads_explicit_nested_tree_ownership` 与 `... tests::scene_template_asset_batch_api_atomically_queues_resident_reload` → **各 1 项通过**；确认同一 outcome 保留 invalidation closure，并可驱动调用方显式移交的 tree ownership。

**2026-10-23 registered nested-tree ownership 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-nested-registry-target -j 1 -p prism_world_runtime --features scene_templates --lib scene_template_provider::tests::registered_nested_tree_retries_failed_invalidation_without_losing_ownership` → **1 项通过**；覆盖注册、失败保旧并留 pending、无新事件 retry 成功、稳定 ID、despawn teardown。

**2026-10-23 selective nested-tree reload 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-nested-index-target -j 1 -p prism_world_runtime --features scene_templates --lib scene_template_provider::tests::registry_indexes_roots_and_leaves_unmatched_tree_handles_stable` → **1 项通过**；确认仅匹配 root-template 的树替换、无关 tree handle 保持稳定。

**2026-10-23 M5 scheduler commit 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-scene-residency-target -j 1 -p prism_scene --no-default-features streaming::tests` → **3 项通过**；`cargo check --target-dir /private/tmp/prism-scene-residency-target -j 1 -p prism_scene --no-default-features` 通过。覆盖预算排序、单批成功、重复 identity 和 stale source fail-closed。

**2026-10-23 M5 CPU cell proxy reload 验证**：`cargo test -p prism_world_runtime --features proxy_host --lib proxy_cell_host_tests --offline` → **21 项通过**；覆盖 same-sector 成功 replacement、host failure 保留旧 proxy generation，以及 coordinator、解码、容量和 panic 边界。该验证只证明 `ProxyCellHost`/`ProxyRegistry` seam，不证明 scheduler action 的通用 ECS/proxy 执行器、ECS 物化/反物化或百万规模性能。

**2026-10-23 M5 residency execution/result commit 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-world-transition-target -j 2 -p prism_world --features scene_host --lib --offline` → **37 项通过**；覆盖 transition contract、records 回写、stale preflight 在 stream/host 前 fail-closed，以及后续 host failure 时保留成功前缀。未运行全 workspace 测试或性能基准。

**2026-10-23 M5 SceneEcsHost records bridge 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-world-scene-apply-target -j 2 -p prism_world --features scene_host --lib scene_host:: --offline` → **31 项通过**；另以同 target 运行 `scene_plan_with_records_commits_provider_transition_after_scene_stream_work` → **1 项通过**，直接确认 typed provider 成功后 caller record 更新。覆盖 `SceneEcsHost` 普通 scene plan 的编译与回归路径，含持久化 wrapper 的现有测试。

**2026-10-23 M5 residency batch executor 验证**：`rustfmt --edition 2024 pkg/prism_world/src/lib.rs pkg/prism_world/src/scene_host.rs pkg/prism_world/src/scene_host/plan_application.rs` 后，`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-world-batch-target -j 1 -p prism_world --features scene_host --lib --offline` → **38 项通过**；覆盖 scene host reload/persistence、provider transition、records 回写及失败成功前缀。随后运行 `... cargo test ... --lib scene_host::tests --offline` → **4 项通过**，新增覆盖完整 target 解析失败时 provider 不发生 side effect。该验证不宣称 provider 外部资源、GPU proxy 或 persistence 的跨系统原子回滚。

**2026-10-23 M6 identity migration 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-scene-migration-target -j 1 -p prism_scene --offline` → **155 unit + 1 doctest 全绿**；覆盖完整/重复/非法映射、根 ID 保留、plan hierarchy/FieldSlot/name/tier 与登记的实体列引用改写、持久化属性和 reserved structural IDs。组件字段 identity/path 语义迁移、跨平台 replay harness、目标平台一致性以及 world transaction log 回滚仍未完成。

**2026-10-23 M6 schema field identity migration 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-scene-migration-target -j 1 -p prism_scene --offline` → **156 unit + 1 doctest 全绿**；新增 schema owner 提供的 component ID + `FieldPath` 唯一映射，覆盖 property、persistent snapshot 与 override delta 的 key 转换、缺少映射与目标冲突拒绝，并确认 property value 不变。反射字段自动发现、opaque component payload 语义 callback 链接、跨平台 replay 与 world transaction log 回滚仍未完成。

**2026-10-23 M6 scene snapshot codec 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-scene-persistence-target -j 1 -p prism_scene --offline` → **151 unit + 1 doctest 全绿**；新增 PRSI round-trip、截断和 snapshot byte budget 测试，同时回归 scene template/override/reload/materialize/nested runtime。该验证不宣称组件语义迁移或跨平台 replay harness 已完成。


**2026-10-23 M6 durable multi-cell replay failure atomicity 验证**：`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-world-scene-apply-target -j 1 -p prism_world --features scene_host --lib durable_atomic_multi_cell_replay_failure_keeps_all_old_cells_authoritative --offline` → **1 项通过**；在两个 cell 的 replacement 已构造后令 typed provider replay 失败，确认旧 root、两份 ownership 和 ECS entity 数保持不变。该证据覆盖 world-owned cell ownership 发布边界，不表示 provider 外部副作用可回滚，也不代表 PRSI scene snapshot 已自动转换为 world transaction delta。

**2026-10-23 M6 canonical wire 与跨 target 编译验证**：PRSI 空 snapshot 新增固定字节向量，锁定 magic/version、GUID little-endian、optional instance tag 和 property/structural count 顺序；`CARGO_INCREMENTAL=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-scene-migration-target -j 1 -p prism_scene --no-default-features --offline` → **157 unit + 1 doctest 全绿**。`cargo check -p prism_scene --no-default-features --target x86_64-unknown-linux-gnu --offline` 与 `--target x86_64-pc-windows-msvc --offline`（各自独立 `/private/tmp` target）均通过。这验证了两种 target 的编译可用性及同一源代码固定 wire contract，尚未运行 Linux/Windows 原生 replay harness 或比较跨平台 runtime 输出/浮点一致性。

**2026-10-23 M6 scene property ↔ world transaction bridge 验证**：snapshot→prior-state sparse diff 补齐后，`CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-world-scene-bridge-target -j 1 -p prism_world --features scene_host --lib --offline` → **44 项通过**；显式一对一实体映射与 `(ComponentTypeId, FieldPath) ↔ FieldId`/value-kind schema 将 scene snapshot 与 prior world state 做双向差分：新增/修改编码为字段值，移除编码为 `Delete`，相同值省略；pure transaction builder 以 prior `WorldState` 捕获精确 inverse 和 sequence，再经 replay、PRSI snapshot reconstruction、undo/redo round-trip。结构操作留在 companion PRSI snapshot；重复/缺失映射和值类型不匹配 fail-closed。对应 `cargo clippy ... -p prism_world --features scene_host --lib --no-deps --offline -- -D warnings` 通过。all-targets Clippy 的既有 benchmark unsafe allocator lint 与 provider 持久化发布集成仍未解决；此桥不自动捕获 ECS/OverrideSet、不替 provider 将 journal 和 companion snapshot 做崩溃原子提交，也不把结构 operations 编成可并发字段 transaction。

**2026-10-23 M6 companion durable batch bridge 验证**：首次 `... cargo test --target-dir /private/tmp/prism-world-scene-companion-target ...` → **45 项全绿**，验证一次 `FileJournal::append_batch` 可在 close/reopen/replay 后同时恢复 sparse property delta 与 PRSI `Bytes` companion（含按序 structural op）；builder 检查 companion field 不与同批属性字段冲突，并要求调用方显式提供 companion 的 object/field/transaction identity。后续硬化添加 transaction ID 重复预检与未变化 companion bytes 的省略；ID 唯一性使用有序集合，复杂度 O(n log n)，避免触及 journal 单批 65,536 transaction 上限时的二次前缀扫描。`CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 RUSTFLAGS='-C debuginfo=0' cargo test --target-dir /private/tmp/prism-world-scene-idset-target -j 1 -p prism_world --features scene_host --lib --offline` → **46 项全绿**；相同 target 的库级 Clippy `--no-deps -- -D warnings` 通过。append 返回 I/O error 仍可能是提交结果不确定，需重开恢复判定；provider 自动采集 PRSI 并注入 companion transaction 仍未接通。

**2026-10-23 M6 provider capture/replay contract 与 companion restore bridge**：`SceneEcsProvider::capture_scene_persistence` 与 `replay_cell_persistence` 均为必需接口，不再有默认静默成功实现；前者返回显式 schema、scene batch、actor/clock、transaction IDs 与 companion identity，host 基于同一 prior log state 构造 property + PRSI companion batch。`ScenePersistenceSchema::snapshot_from_world_state` 从显式 companion object/field 读取 bytes，按 caller-provided `PersistenceDecodeLimits` 有界解码 PRSI，以 companion 的 template/instance/有序 structural ops 为骨架，再按显式 entity identity 和 field schema 从 replay state 重建属性；缺 companion、错误 wire 或错误 value kind 均 fail closed。provider 仍负责把结果应用到 typed ECS。原裸 transaction capture 回调已移除。host eviction 测试覆盖 companion durable append；bridge reopen 回归覆盖属性与结构操作从 journal replay 重建，缺失及错误 companion kind 均拒绝。bridge 定向测试 `cargo test --target-dir /private/tmp/prism-world-scene-apply-target -j 1 -p prism_world --features scene_host --lib scene_host::persistence_bridge::tests --offline` → **7 项全绿**。这不代表通用 ECS schema 自动采集、应用层自动装配、外部 provider side effects 回滚或端到端存档回滚已完成。

新增 `.github/workflows/prism-scene-portable.yml` 在 Ubuntu 与 Windows runner 上分别原生运行 `prism_scene` 全测试和 `prism_world` scene-host 测试；这是持续集成门禁定义，实际 runner 成功记录需等该 workflow 在托管 CI 执行后确认。专用 job 不启用全局 `-D warnings`，因为目标依赖 `prism_ecs` 当前存在与该功能无关的 feature-gated dead-code warning；编译错误和测试失败仍会使 job 失败。

**Scene host 必需 persistence inventory**：`SceneEcsProvider::persistence_objects` 不提供空列表默认值，provider 必须枚举 cell 的全部 world persistence object；host 在 durable load/reload 中合并既存 ownership inventory 与 provider inventory，并验证 `ScenePersistenceRestoreLayout` 的 companion object 确实在其中。测试覆盖遗漏 companion 时、scene spawn 之前 fail closed。

---

## 28. 场景实例空间索引（scene-scoped instance spatial index）

### 28.1 定位：对 §27 边界的一次正面回应

§27 明确写过「空间索引、proxy⇄ECS 执行和 GPU 上传仍由上层 crate 实现并消费这些数据，不在 `prism_scene` 内复制一份平行真相源」。本节新增的模块不是对这条边界的推翻，而是对它的一次细化：

- 索引的**键是场景身份**，不是实体身份：`InstanceRef { path, local, entity }`，`path` 是场景树里的嵌套槽路径（父路径 + `child.slot_root`），`local` 是模板局部实体 id。查询回答的是「**这棵树的这些实例**里哪些落在范围内」，与「世界里哪些实体互相重叠」是两个不同的问题。
- 索引**不持有变换真相**：世界 AABB 通过 `WorldBounds` trait 由调用方注入（接世界入口在 `materialize` feature 下），`prism_scene` 不解析 `Transform`/`GlobalTransform`，不与世界侧 per-entity broadphase 竞争，也不缓存任何可被原地更新悄悄写脏的派生量——刷新必须由调用方显式发起（见 28.5）。
- 因此世界侧 broadphase 依然是唯一的世界真相源；本模块只是让**同一批场景实例**在可见性剔除、交互选取、风场/物理影响集采集这三条高频路径上共享一份确定性的层级加速结构，而不必各自退化成对实例列表的线性扫描。

### 28.2 结构选型：扁平数组 BVH，而不是均匀网格

选**扁平数组 BVH**：`nodes: Vec<BvhNode>`，节点为 `{ bounds: Aabb3, kind: Leaf { start, len } | Branch { left, right } }`，`LEAF_CAPACITY = 4`，中位切分，切分轴取**质心跨度最大**的轴（并列取最低轴），排序键 `(centroid[axis], InstanceRef)` 全序。四条理由按重要性排序：

1. **分布未知且极不均匀**。预制体实例天然成簇（同一棵树的所有子物体可能挤在几米内），而一棵完整场景树横跨公里级。均匀网格必须先选 cell size：选小了成簇区退化成链表，选大了稀疏区扫整格；BVH 没有这个超参数，自适应生成层级。
2. **大包围盒不被复制**。网格会把跨多个 cell 的实例复制进每个 cell（内存与去重成本随跨度增长），BVH 每个实例只属于一个叶子，内存 O(n)。
3. **射线查询天然**。`raycast` 需要按参数顺序剪枝，BVH 节点的包围盒给出单调的 entry 参数；网格必须走 3D DDA 并逐 cell 排序，代码量与平局语义都更难保证确定。
4. **确定性更容易证明**。BVH 结构由「实例集合 + 全序排序键」唯一决定；网格结构还取决于 cell size 与实例→cell 的分配顺序。

代价如实记录：`refresh_incremental` 只做 refit 不重构树，实例大幅移动后叶子的空间划分会退化，恢复查询性能必须走 `refresh`（重建）；不排序实例、不并行构建、不提供动态插入/删除。

### 28.3 数据模型与确定性

- **整数毫米**：`Aabb3 { min: [i64; 3], max: [i64; 3] }`，构造即校验 `min <= max` 与坐标范围 `±MAX_COORD_MM = 2^40`（约 ±1.1e9 米）。`f64` 只在三个入口出现一次——`Aabb3::from_f64_bounds`、`Ray3::from_f64`、`quantize_metres_to_mm`（round-half-away-from-zero）——量化之后不再有任何浮点比较参与裁决。
- **构建与插入序无关**：`build` 先按 `(path, local)` 全序排序 → 查重（同一 `(path, local)` 出现两次即 `DuplicateInstance`，失败不产索引）→ 由排序后的路径生成**规范路径表**（`InstanceRef::path` 是表下标，因此与输入顺序无关）→ 递归中位切分。结构只依赖集合，`same_index` 逐位比较路径表、条目数组、键数组、键→槽映射与节点数组。
- **精确的距离与射线参数**：球/点距离用 `i128` 平方距离（无开方、无 epsilon）；射线用精确有理数 `t = num/den`（`den > 0`），比较靠 `i128` 交叉相乘。范围上界保证 `num <= 2^41`、`den <= 2^31`，交叉积 `< 2^72`，永不溢出 `i128`。
- **全序 tie-break**：所有裁决在整数上完成，同值一律由 `InstanceRef`（路径下标 → local → entity）全序决定，因此不存在「浮点相等之外的重排」这类不确定缝隙。

### 28.4 查询语义

| 入口 | 语义 |
|---|---|
| `query_aabb(&Aabb3)` | 包围盒相交（闭区间，接触即命中）；结果按 `InstanceRef` 升序 |
| `query_sphere(centre, radius_mm)` | 中心到盒子平方距离 `<= radius²`（闭区间；`radius = 0` 表示「盒子含该点」）；负半径 `InvalidSphere` |
| `interaction_range(centre, radius_mm)` | 与 `query_sphere` 逐位相同的答案，单独命名是因为它是风场/物理影响集的采集入口，语义必须固定 |
| `raycast(&Ray3)` | 最近命中；`t = 0` 从 origin 起算，origin 在盒内即命中 `RayParam::zero()`；`enter > exit` 或 `exit < 0` 为未命中；同 `t` 由 `InstanceRef` 全序裁决；返回 `Option<RayHit { instance, t }>` |

查询结果写入索引内部缓冲后按 `InstanceRef` 全序排序，再以 `&[InstanceRef]` 借出（借用 `&mut self`，下一次查询覆盖）。因此「同一实例集合 → 同一返回顺序」与遍历顺序、插入顺序、节点访问顺序全都无关，可以逐位断言。空索引对四类查询都返回空且 `node_tests == 0`。

### 28.5 与实体更新的协作：两种刷新，成本写明

原地更新（§27 的 `update_instance_in_place` / `apply_prepared_scene_tree`）只改组件列，不会通知索引——派生结构必须显式刷新。两个入口的语义与成本：

| 入口 | 条件 | 结构变化 | 成本 |
|---|---|---|---|
| `refresh` / `refresh_instance` | 无条件 | 规范重建，结果与从零 `build` **逐位相同**（`same_index` 断言） | 收集 O(n) + 排序 O(n log n) + 构建 work；复用 spare 缓冲，热路径不新分配 |
| `refresh_incremental` | `(path, local, entity)` 序列与索引完全一致 | 只改写叶子 bounds 并自底向上 refit（节点逆序，子下标恒大于父下标，不需要栈） | O(nodes)，无分配，`report.work == nodes`；`RefreshMode::Refit` |
| `refresh_incremental` | 集合有任何增删/替换 | 回落 `refresh` | 同重建，`RefreshMode::Rebuild` |

`RefreshReport` 用 `added / removed / replaced / moved / unchanged / skipped` 区分「集合变了」与「只是动了」，调用方可据此选择「先 refit 观察、退化后再重建」的廉价策略。refit 不重构结构：正确性不受影响（父盒始终是子盒并集），但实例大幅移动后节点盒会互相重叠、剪枝变差。**不提供单点插入/删除**——那会破坏「结构只依赖集合」这一确定性前提，增删一律走重建。

### 28.6 预算与 fail-closed

四项预算全部在产生副作用之前或之中检查，超限返回结构化错误：

| 预算（`SpatialIndexLimits`） | 默认 | 检查点 | 超限错误 | 失败后果 |
|---|---|---|---|---|
| `max_instances` | 65 536 | 收集条目时（生效值 `min(limits.max_instances, MAX_INDEXED_INSTANCES = 2^22)`） | `InstanceBudget { limit, count }` | 不建索引 |
| `max_nodes` | 131 072 | 每次 `push` 节点前 | `NodeBudget { limit, count }` | 构建中途失败，候选数据丢弃，**不产部分索引** |
| `max_build_work` | 4 194 304 | 每个节点（`entries.len() + 1` 累加） | `BuildWorkBudget { limit, work }` | 同上 |
| `max_query_results` | 4 096 | 每次写入结果前 | `QueryBudget { limit, count }` | 清空本次结果并返回错误（**不返回截断集**，避免调用方把不完整影响集当完整） |

`build` 返回 `Result`，失败即无索引可用；`refresh*` 先构建到 spare 工作区，成功才 `swap` 进正式数据，失败归还 spare、旧索引逐位不变（`a_failed_refresh_leaves_the_previous_index_intact` 直接断言这一点）。

### 28.7 可执行证据与真实数字

`pkg/prism_scene/text/unit/spatial_index.rs` 新增 15 项测试（全套 **220 passed / 0 failed / 1 ignored + 1 doctest**，基线 205 + 15）：

- **正确性**：400 实例 × 500 次随机 AABB 查询、300 实例 × 400 次随机球查询、400 实例 × 400 条射线（3/4 瞄准随机实例）全部与**独立实现的暴力遍历**（自己写的 slab 与平方距离，不复用索引代码）结果集合逐个相同；另以 `f64` slab 作 oracle 验证整数参数在 `1e-9` 相对误差内一致。
- **确定性**：同一实例集两种插入序 → `same_index` 为真（逐位相同）且查询结果逐位相同；同距射线命中由 `InstanceRef` 全序裁决。
- **增量**：原地改 1/3 实例 bounds 后 `refresh` 与从零 build 逐位相同；集合不变时 `refresh_incremental` 为 `Refit` 且 `work == nodes`；移走一个实例即回落 `Rebuild` 且与从零构建逐位相同。
- **预算**：四项各减 1 都被拒绝，错误变体与 `limit/count` 精确匹配；收紧预算后的刷新失败而旧索引仍逐位可用。
- **性能**（50 次 800mm³ 探测盒，`touched = node_tests + instance_tests`，对比暴力 `queries × instances`）：

| 实例数 | 索引 touched | 暴力 touched | 加速比 |
|---|---|---|---|
| 64 | 78 | 3 200 | 41× |
| 256 | 272 | 12 800 | 47× |
| 1 024 | 1 018 | 51 200 | 50× |
| 4 096 | 1 218 | 204 800 | 168× |

每查询约 1.6 / 5.4 / 20.4 / 24.4 次包围盒测试（暴力恒为 n），即 touched 随规模亚线性增长、加速比随规模上升。**收益规模**：几百个实例起就明显（64 实例已有 41×），因为 BVH 每次查询只走 O(log n) 级节点；反之当查询盒覆盖几乎整个场景（全选、整树遍历）时索引不会比线性遍历更快，这类调用应直接遍历实例列表。

### 28.8 边界

- 接世界入口在 `materialize` feature 下（需要 `prism_ecs::World`）；纯索引与四类查询无 feature 依赖。
- 查询结果借用索引内部缓冲（`&mut self`），不能同时持有两次结果；需要并存时调用方自行复制。
- `refresh_incremental` 只 refit；大幅运动后必须 `refresh` 才能恢复剪枝质量。索引不序列化、不持久化、不跨进程共享，重建是唯一恢复方式。
- `RayParam::distance_millimetres` 是截断后的报告值，精确比较必须用 `RayParam::compare`。
- 坐标为 `i64` 毫米且限制在 `±2^40`、方向分量限制在 `±2^31`；超界输入被拒绝而不是饱和。
- 同一几何放在不同场景树里可能得到不同平局赢家——这是刻意的确定性选择（按 `InstanceRef` 全序），不是几何近似。

## 29. 交互选取层（interactive picking）

### 29.1 定位：索引的消费者，不是第二套几何

§28 的空间索引回答的是「哪些实例的包围盒碰到这个形状」，而编辑器/工具真正要问的是三件更具体的事：光标下最近的是谁、框住的都有谁、拖动时该吸附到谁。这三件事需要的数学索引里已经具备（精确有理射线参数、AABB 粗筛、精确平方距离、`InstanceRef` 全序），所以选取层（`pkg/prism_scene/src/picking.rs`）**只消费**调用方建好的 `SpatialIndex`：不重写 BVH、不复制路径表、不产生第二套平局规则。`Picker { index, masks, limits }` 持有索引与调用方的掩码表，三个动词全部复用索引自己的遍历与排序。

为了支持「在遍历中过滤」而不是「取回来再筛」，§28 的射线查询新增一个纯增量方法：

```text
SpatialIndex::raycast_where<F>(&Ray3, F) -> Result<Option<RayHit>, SpatialIndexError>
where F: FnMut(InstanceRef, &SlotPath) -> bool
```

它在 `slab_entry` 命中之后、`consider_hit` 之前询问调用方；被拒绝的实例不参与最近命中的比较，因此剪枝上界只由**被接受**的命中推进。既有 `raycast` 退化为 `raycast_where(ray, |_, _| true)`，签名、答案与 `queries/node_tests/instance_tests` 计数逐位不变。这样「先过滤再取最近」与「取最近再过滤」不会给出不同答案，也避免了一次性物化全部命中。

### 29.2 三个动词的语义

- **射线** `pick_ray(ray, filter) -> Result<Option<PickHit>, PickError>`。最近命中按 `RayParam` 精确有理数比较（`i128` 交叉相乘），同参数由 `InstanceRef` 全序裁决。`PickHit { instance, t, point, face, bounds }`：`t` 是精确参数；`point` 是四舍五入到毫米的报告值；`face` 由**未四舍五入**的有理点判决（最低轴优先、同轴 `min` 面优先），所以擦棱射线有确定答案；起点位于盒内时 `t = 0/1` 且 `face = None`。
- **框选** `pick_rect(frustum, bounds, filter) -> Result<Vec<RectHit>, PickError>`。调用方把屏幕矩形反投影成 4 个侧面半空间（可选加近/远两个 cap，`MAX_FRUSTUM_PLANES = 6`），并提供真实体积的**保守**世界包围盒 `bounds`。实现先用一次 `query_aabb(bounds)` 粗筛，再逐实例做平面判定：`contains_aabb`（每平面在盒上的最大值 `<= 0`，精确）给出 `FullyInside`，`intersects_aabb`（每平面在盒上的最小值 `<= 0`）给出 `Partial`。结果按 `InstanceRef` 升序，类别与集合都与暴力判定相同。
- **拖拽吸附** `drag_candidates(anchor, previous, current, filter) -> Result<Vec<DragCandidate>, PickError>`。用 `query_sphere(current, snap_radius_mm)` 取候选（闭区间，与 `interaction_range` 同语义），排除 `anchor` 与拖拽平面之后的实例（`(box.centre - current) · (current - previous) >= 0`，方向为零时全部保留），排序键是 `(精确平方距离, InstanceRef)`；`snap` 是盒上离 `current` 最近的点（逐轴 clamp），`distance_mm` 只是截断平方根供显示，**从不参与排序**。

### 29.3 filter 建模：路径前缀 + 调用方位掩码

`prism_scene` 的实例没有渲染层或玩法标签——既有 `layers` 模块是 override 的分层栈，不是掩码；也没有 tag 组件。所以不做半成品抽象，filter 只组合本 crate 真正拥有的两样标记：

| 子句 | 来源 | 语义 |
|---|---|---|
| `path_prefix: Option<SlotPath>` | 索引的路径表（根 = 空路径） | `path` 以 `prefix` 为前缀；天然选中整棵子树 |
| `required: u32` | `InstanceMasks`（调用方喂入） | `mask & required == required`，必须全含 |
| `any: u32` | 同上 | `any == 0` 或 `mask & any != 0`，至少一位重叠 |
| `forbidden: u32` | 同上 | `mask & forbidden == 0`，一位都不能含 |

所有非空子句取**交集**，全空即全选。位掩码的语义（可见层、可拾取组、gizmo 组、锁定的实例……）完全由调用方定义，crate 只保证「按位与」这一件事，不猜业务。`InstanceMasks` 内部按 `InstanceRef` 排序并二分查找，重复插入取最后一次，因此结果与插入顺序无关；缺省掩码为 `0`。

### 29.4 确定性与平局

- 所有裁决整数或精确有理数：平面符号在 `i128` 里求值（饱和），射线参数是 `RayParam` 比值、交叉相乘比较，距离是精确平方毫米。
- 平局只由 `InstanceRef` 的全序（路径下标 → local id → entity）裁决，从不依赖遍历顺序、插入顺序或任何哈希容器；`InstanceMasks` 也刻意用排序数组而不是 map。
- 同一 `Picker` 状态、同一输入跑两遍，三个动词的返回值逐位相等；两个独立构建的索引（相同插入序）给出相同答案。

### 29.5 预算：拒绝，而不是截断

`PickLimits { max_candidates, max_results, max_work, snap_radius_mm }`（默认 4 096 / 1 024 / 1 048 576 / 500）。语义是 **fail-closed**：要么完整答案，要么显式 `PickError`，绝不返回半份结果。零预算合法且拒绝任何需要它的选取。

| 预算 | 检查点 | 错误 |
|---|---|---|
| `max_candidates` | 粗筛结果复制后、逐实例分类前 | `CandidateBudget { limit, count }` |
| `max_results` | 每次 `push` 结果前 | `ResultBudget { limit, count = limit + 1 }` |
| `max_work` | 查询与分类之后 | `WorkBudget { limit, work }` |
| 索引 `max_query_results` | 索引遍历中 | `PickError::Index(QueryBudget { limit, count })` |

`work` 的口径写死为「索引 `node_tests + instance_tests` 增量 + 被分类的候选数（射线另加 1 个报告单位）」，测试用 `max_work = 0` 断言这条口径确实开销为正。射线与拖拽的 work 是**查询后校验**（索引遍历本身无法中途打断），框选则连索引的 `max_query_results` 一起生效——这一点如实写在这里，不假装成了遍历内中断。

### 29.6 可执行证据与真实数字

`pkg/prism_scene/text/unit/picking.rs` 共 12 项（crate 测试 220 → **232 passed / 0 failed / 1 ignored**，另有 1 项 doctest 通过）：

- **射线 vs 暴力**：12 实例（3×2×2 网格、800mm 立方、间距 3 000mm）× 60 条射线（6 条手写：正面/斜射/擦边/反向/上方未命中/起点在盒内；30 条 seed 随机；24 条瞄准盒内点），**28 命中 / 32 未命中**；每条射线的命中实例与精确有理参数都与独立写的有理数 slab 参考逐个相同。
- **平局**：两实例共享同一盒 → 参数同为 `2000/1`，低 local 胜出，反转插入顺序答案相同；擦棱射线仍确定报 `MinX`。
- **框选三类**：15 实例（5 全内 / 5 跨面 / 5 全外）+ 16 个 seed 随机盒 → 命中 10、升序、无重复、前 5 `FullyInside` 后 5 `Partial`，集合与标记都与逐轴暴力判定相同；7 平面与 3 平面被 `from_planes` 拒绝。
- **保守超集**：4 平面锥体（内部 `x >= 2|y|`、`x >= 2|z|`）下 2 000mm 立方盒没有任何角点在内，仍被报 1 个 `Partial`，同时 `contains_aabb` 为假——即「可能多报、绝不漏报」；`with_caps` 补齐到 6 平面成功，第 7 平面被拒。
- **拖拽**：200/400/500mm 三档严格升序，`distance_squared` 与逐轴重算一致、`snap` 为 clamp 点；同距 500mm 的两个实例按全序，501mm 落在闭区间外，拖拽平面之后的盒被剔除、零方向时重新出现，`anchor` 从不入选。
- **filter**：路径前缀选中子树（根/`[1]`/`[1,3]`/`[2]`/缺失前缀→空）；`all` / `any` / `without` 子句各自正确；前缀与掩码组合时取交集（`prefix[1] + any(0b0001)` 为空，而 `any(0b0001)` 单独命中 `{0,2}`）。
- **预算**：`CandidateBudget { 2, 5 }`、`ResultBudget { 1, 2 }` 与 `{ 0, 1 }`、`WorkBudget`（`work > 0`）、拖拽 `ResultBudget { 1, 2 }`、索引 `QueryBudget { 1, 2 }` 全部按变体与 `limit/count` 精确断言。
- **两遍逐位相同**：两个独立索引上 `pick_ray` / `pick_rect` / `drag_candidates` 三组结果逐位相等；`InstanceMasks::from_pairs` 反转输入顺序仍相等。

`cargo fmt -p prism_scene -- --check` 通过；`cargo clippy -p prism_scene --all-targets --no-deps --offline -- -D warnings` 通过（新增/改动文件零告警；`prism_ecs/src/reflect_bridge.rs` 既有的 dead-code 告警属依赖 crate，未修改）。

### 29.7 边界

- **实例没有朝向**：索引只存世界 AABB，因此命中只报 AABB 面法线与入射点（外加相对盒最小点的 `local_point`）；要得到实例空间法线必须由持有 transform 的调用方自行映射。这是数据结构后果，不是遗漏。
- **框选是保守的**：对细长斜面实例会多报 `Partial`；需要精确可见性时调用方二次筛选。反过来，调用方给的 `bounds` 必须是真实体积的保守包围盒，否则粗筛会漏。
- **平面数上限 6**（4 侧面 + 近远 cap）；更复杂的凸体应合成多次选取再并集。
- **`pick_rect` 会分配**：返回带分类标记的 `Vec`，不复用索引内部缓冲；大批量框选时分配是主要成本。
- **预算是拒绝而非分页**：想分页必须自己按路径/掩码切片多次调用。
- **刷新会使掩码表失效**：`InstanceRef` 的 entity 归属随刷新改变，而 masks 以 `InstanceRef` 为键，刷新后必须重新喂表（`Picker::index_mut` 文档已写明）。
- **报告值不是裁决值**：`PickHit::point` 四舍五入到毫米、`DragCandidate::distance_mm` 是截断平方根，精确裁决只用 `t` 与 `distance_squared`。

## 30. 模板热重载（2026-12-31 追加，SHIPPED）

§13 把「热重载与 override 保全传播」定在语义层，但没回答三件工程问题：模板内容变了以后每个存活实例该走哪条路、一条路径里失败怎么办、以及为什么可以不做回滚。`pkg/prism_scene/src/template_hot_reload.rs`（`materialize` feature）补齐这三点，模块级细节见 `pkg/prism_scene/docs/template_hot_reload_design_zh.md`。

- **版本**：`TemplateVersion::of(&TemplateView)` 是输入字节的纯函数（FNV-1a 64 覆盖 wire version/guid/schema/plan 结构/名字表/嵌套槽/驻留提示/依赖表），`relate` 给出 `Unchanged | ContentChanged | DifferentTemplate`；guid 不同不是重载，计划阶段直接拒。
- **计划**：`plan_hot_reload(&World, &[SceneTreeSpawn], &ReloadRequest)` 只持 `&World`，所以「先算热搜后落地」在签名层面就不可能写。`ReloadPlan` 自足（不借用两个视图），可存储、可打日志、可逐字段比对。分类判据只有一套：形状（locals 集合 / hierarchy 边集合 / 嵌套槽 root 集合）变化即 `Rebuilt`；否则在 `ComponentId` 空间做集合算术，`target == live` 为 `InPlace`、有增删为 `Migrated`。
- **零改动**：`World` 不可 clone，因此不设计回滚而设计「一切可拒绝判断都在写入前」。`prepare_hot_reload` 把每个实例翻译成既有 `UpdateCandidate` 并交给 `prepare_scene_tree`，`ReloadValues::writes` 在这一阶段就把全部 `ComponentWrite` 算好再 move 进 `SlotUpdate`（值源失败全部落在写入前）；`required_closure` 沿 `ComponentInfo::required()` 求传递闭包，必须被「旧声明集 ∪ 非删除写入」覆盖，否则 `Rejected(RequiredComponents)` —— 正是这条堵住了「写入已落地后 `LayoutNotApplied`」的裂缝。`PreparedReload` 标 `#[must_use]`，`discard` 取回旧代。
- 证据（`pkg/prism_scene/text/unit/template_hot_reload.rs` 12 项）：三类分类各一例、计划阶段与构造器失败两种零改动、必需组件闭包越界拒绝、四项预算减一被拒、同输入两遍计划与结果逐字段相等；`cargo test -p prism_scene` 244 passed + 1 ignored + 1 doctest（基线 232）。
