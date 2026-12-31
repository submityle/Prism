# Prism 与 Unreal / Unity / Godot 的设计对比

> **副标题**：四台引擎把「真相」放在哪里，以及 Prism 押注了什么
>
> **基线**：`main@39e890f90b`（2026-10-29）+ 工作树 1131 条未提交改动；实测环境 Apple M2 / Metal。外部引擎以公开架构文档与公开演讲为准，不引用任何源码。
>
> **外部版本坐标（2026-11-09 核实）**：Unreal Engine **5.8**（2026-06-17，UE5 世代最后一个 major；MegaLights 转 Production Ready、Lumen Lite Beta 为手持默认 60fps、Nanite 骨骼/Assembly 可用、Verse 未随 5.8 发布）；Unity **6.6**（2026-09-02；6.7 LTS 计划 2026 Q4，截至本文仍 Beta；Fast Enter Play Mode 默认、Content Directory 取代 AssetBundle、RenderGraph 自 URP 17 默认、DOTS 仍是 Entities 1.4.8 包组合）；Godot **4.7.2**（4.7 于 2026-06-18；HDR 输出、AreaLight3D、新 Asset Store；CompositorEffect 自 4.3，RenderingDevice 仍是专家级底层，GDExtension 跨小版本需重编）。
>
> **成稿**：2026-11-09。
>
> **性质**：设计层对比，不是功能清单对比，也不是画质/性能跑分。所有 Prism 主张尽量给出 `docs/...md:行号` 或 `pkg/.../x.rs:行号`；外部引擎只描述其公开的构成性机制。
>
> **一句话**：UE、Unity、Godot 的差别是「用哪种对象模型统一一切」；Prism 的差别是「拒绝用同一个模型统一一切」——它把仿真真相、作者真相、内容真相、脚本真相拆成四层，各自有独立身份与契约。这是四台引擎里唯一真正的宪法级分歧，但目前只在契约层兑现，产品层还没有下水。

---

## 0. 结论先行

### 0.1 四台引擎的「宪法」各一句话

| 引擎 | 宪法 | 代价 |
|---|---|---|
| **Unreal Engine 5** | **UObject 是唯一公民**：世界是可变对象图，GC 管生命周期，反射管序列化/编辑器/Blueprint，cook 把对象图压成包 | 对象图同时承担编辑、运行、序列化、脚本、复制、GC，任何一层改动都牵动全身；DOTS 式数据路径只能旁路（MassEntity） |
| **Unity 6.6** | **托管对象 + 组件即行为**：GameObject/Component 是真相，`.meta` 的 GUID 是身份，C# 是行为，编辑器在进程内直接改序列化对象 | GC 与托管边界限制性能上限；domain reload 在 6.6 由 Fast Enter Play Mode 默认缓解、Unity 7 计划移除；DOTS/ECS 仍是另一个世界，不是默认世界 |
| **Godot 4.7** | **场景树即程序**：Node 树既是作者结构也是运行时结构，脚本挂在节点上，server 是派生层，编辑器自己也是一个 Godot 应用 | 概念最少、一致性最高，但对象粒度与渲染/流送/大世界能力在 AAA 规模上要外挂 |
| **Prism** | **真相分层**：ECS 是仿真真相，Scene 是作者态模板（编译成实例化计划），Asset 是内容寻址派生，Render 是每帧编译的计划，Editor 是 Document 客户端 | 没有一个「万能对象」承载工具与脚本的直觉；必须自己重建四层产品化：内容管线、编辑器、运行时验证、生态 |

### 0.2 最重要的判断

**范式差成立，产品差不成立。**

- 在**设计宪法**层面，Prism 有四项东西是三家都没有的：身份分层、派生数据契约、编辑真相分离、RCC 因果程序。这不是「把 UE 的最佳实践抄得更严格」，而是换了「什么是真相、什么算身份、什么算执行」的定义。
- 在**产品**层面，Prism 是四台引擎里唯一没有下水的：按仓库自己的审计，十项「可运行引擎」判据只过 2 项（资产 CLI 端到端、编辑器开窗出帧），渲染主链 0 pass / 0 draw，动画运行时不存在，物理/音频/世界系统都没有进帧循环。
- 因此本文的结论必须分两层读：**设计上 Prism 是四台里最自洽的；交付上它是四台里最远的。** 把这两件事混为一谈，既会高估 Prism，也会低估 UE/Unity/Godot 把架构磨成产品的能力。

### 0.3 本文不做什么

- 不做功能清单对比（「谁有 Nanite」这种问题在 §6 一张表解决）。
- 不做画质/性能跑分（Prism 没有可跑的基线，任何跑分都是伪造）。
- 不把「设计文档写了」当成「引擎有」。本文对 Prism 的每条主张都按 L0–L4 五档标注（设计/接口/库级/生产接线/真机验收），缺证据就写缺证据。

---

## 1. 判定框架

### 1.1 不看功能表，看四个宪法问题

功能表只能说明「有没有做」，不能说明「为什么这样造」。四台引擎的真正分歧在四个问题上：

1. **世界的真相是什么？** 对象图、场景树，还是 ECS 表？
2. **身份由什么决定？** 指针/实例 ID、路径、GUID，还是内容哈希/确定性派生？
3. **变更如何传播？** 每帧 tick 全量扫、事件/委托、脏标记，还是依赖图按需拉取？
4. **编辑期与运行期是什么关系？** 同一个世界、同一个进程，还是两个世界、一条协议？

这四个问题决定了引擎的「形状」，也决定了它后面能长成什么、长不成什么。

### 1.2 证据阶梯

本文沿用仓库自己的 L0–L4 口径（`docs/prism_engine_completion_status_20261102_zh.md:46-56`）：

| 档 | 含义 |
|---|---|
| **L0** | 只有设计稿/空壳 |
| **L1** | 类型、接口、shader 文本齐全，能编译 |
| **L2** | 库级实现，单测/集成测试能跑 |
| **L3** | 被可运行二进制调度，有真实数据流 |
| **L4** | 真机端到端验收，且有门禁守住 |

对 UE/Unity/Godot，本文只讨论其公开的**设计机制**，默认它们在其目标平台上已是 L4；对 Prism，逐项标实际档位。

### 1.3 三条纪律

1. **不因为「设计先进」就给交付打分。** 设计先进是必要条件，不是充分条件。
2. **不因为「UE 有 20 年」就拒绝承认范式差。** 护城河是产品化能力，不是架构本身不可超越。
3. **不把「严格工程」包装成「次世代」。** 大量测试、契约文档、CI 门禁是工程成熟度，不是范式创新；两者必须分开评价。

---

## 2. 四台引擎的真相位置

### 2.1 Unreal：对象图是唯一真相

UE 的世界是 `UWorld` 里的一棵 `AActor`/`UActorComponent` 对象图。这个对象图同时是：

- **编辑真相**：编辑器直接操作这些对象，Details 面板由反射生成，Undo/Redo 记录对象属性事务。
- **运行真相**：Gameplay 在这些对象上跑 Tick、复制、GC。
- **序列化真相**：`.uasset`/`.umap` 是对象图的序列化；cook 是对象图的平台化重写。
- **脚本真相**：Blueprint 是对象图的反射式 VM；C++ 与 BP 共享同一套 UObject 反射。
- **生命周期真相**：GC 决定对象何时死；`UObject*` 是强引用，`TWeakObjectPtr`/`FSoftObjectPath` 是弱引用。

**这是 UE 最强的设计，也是它最重的设计。** 强在「一个模型解决所有问题」：编辑器、脚本、复制、序列化、资产引用都用同一套身份（UObject 指针 + 包路径 + FName）。重在「所有问题都耦合在一个模型上」：改 GC 影响编辑器，改序列化影响 cook，改反射影响 Blueprint，改编辑器影响运行时。MassEntity、Niagara、Nanite、Lumen 这些数据密集型子系统，本质上都是在这个对象图旁边另开一条数据路径，而不是替换它。

UE5 的渲染则走了另一条路：**RDG（Render Dependency Graph）** 是每帧重建的声明式帧图，瞬态资源、pass 剔除、屏障、异步计算、并行翻译都是自动的。但 RDG 只覆盖「一帧之内」，不覆盖「世界是什么」；世界仍然是对象图。

**一句话**：UE 用对象图统一「世界」，用帧图统一「一帧」。

### 2.2 Unity：托管对象降低门槛，代价是两套世界

Unity 的世界是 `GameObject` + `Component` 的托管对象图，行为由 `MonoBehaviour` 的 C# 方法承载。它的身份是 `.meta` 文件里的 GUID + 文件路径；序列化是 YAML/SerializedObject；编辑器在进程内直接改这些对象，Inspector 由反射/序列化驱动。

Unity 的设计选择是**降低门槛**：C# 托管对象、组件即行为、拖拽即装配、Asset Store 生态。代价也很清楚：

- **GC 与 domain reload**：托管对象带来分配与停顿；脚本重编译仍要重载域。Unity 6.6 的 Fast Enter Play Mode 已把「进入 Play」的域重载默认关掉，但编译期重载与 GC 停顿没有消失。
- **两套世界**：DOTS/ECS/Burst 是另一套世界（`Entity`、`IJobChunk`、`BlobAsset`），和 GameObject 世界并行存在，不是默认路径。绝大多数项目仍然活在 GameObject 世界。
- **性能上限**：GameObject 世界的 draw call、更新遍历、序列化开销，决定了它很难做到 UE5 级别的万人同屏/大世界。
- **身份耦合**：GUID 绑定在 `.meta` 旁车上，移动/复制/合并资产时要小心 `.meta`；路径与 GUID 双身份，历史上出过不少事故。

渲染侧，Unity 的 **SRP RenderGraph** 与 UE RDG 同属「声明式帧图」范式，HDRP/URP 是策略层；Native RenderPass 合并是它比较有特色的地方。但 Unity 没有 Nanite/Lumen 级别的虚拟几何与实时 GI；HDRP 的 SSGI/光追 GI 是另一档。

**一句话**：Unity 用托管对象换上手速度，用生态换性能上限；DOTS 是补救，不是重写。

### 2.3 Godot：场景树即程序

Godot 的世界是一棵 `Node` 树。Node 同时是：

- **作者结构**：场景（`.tscn`）就是一棵 Node 树，预制体（`PackedScene`）也是。
- **运行时结构**：`SceneTree` 就是运行时的世界；`process`/`physics_process` 沿树传播；信号（signal）沿节点连接。
- **脚本宿主**：GDScript/C# 脚本挂在 Node 上，`get_node` 沿树取。
- **编辑器结构**：编辑器自己也是一个 Godot 应用，用同一套 Node/SceneTree/资源系统构建。

这是四台引擎里**概念最少、一致性最高**的设计：学会 Node 和 Scene，就学会了整台引擎。Godot 4 的 `RenderingDevice` 是显式图形 API 的薄封装，`CompositorEffect` 允许自定义后处理，但没有自动帧图；`RenderingServer`/`PhysicsServer` 是 Node 树之下的派生层。资源侧 `.import` 旁车 + `.godot/imported` 缓存，简单直接。

代价是规模：Node 是对象粒度，树遍历是每帧成本；大世界流送、虚拟几何、实时 GI、主机级渲染，都需要在树之外另建系统。Godot 的哲学是「小团队能理解、能改、能跑」，不是「AAA 全都要」。

**一句话**：Godot 用场景树统一作者与运行时，用简单换规模。

### 2.4 Prism：真相分层

Prism 拒绝「一个模型统一一切」。它把四类真相拆开，每类有自己的身份、生命周期与契约：

| 真相 | 载体 | 身份 | 生命周期 | 消费者 |
|---|---|---|---|---|
| **仿真真相** | ECS World（chunked archetype） | `Entity`（代际索引） | 帧内/回滚/快照 | 游戏逻辑、物理、渲染提取 |
| **作者真相** | Scene（Template/Instance/Override） | `PersistentId`（确定性派生） | 编辑期→烘焙→实例化 | 编辑器、流送、Prefab |
| **内容真相** | Asset 包（`.prism`/`.ucas`） | `AssetId`（128-bit，随包走） | 导入→派生→cook→发行 | 加载器、DDC、打包 |
| **脚本真相（设计）** | RCC 程序（Cell/Effect/State） | `StableId`（契约+锚点+结构路径） | epoch 热更新 | 图编辑器、WASM、运行时（RCC 本体 0 代码） |

渲染不是「第五种真相」，而是**每帧从仿真真相编译出来的计划**：frame graph 接收声明式 pass，输出被剔除、排序、别名、加屏障、分队列、可并行录制的不可变执行计划。编辑器也不是「第五种真相」，而是**对 Document 的命令流 + 对 Runtime 的协议客户端**。

这四层拆分带来的直接后果：

- **每一层可以独立演进**：换渲染器不影响 Scene，换脚本后端不影响 ECS，换编辑器不影响运行时。
- **每一层可以独立验证**：资产有确定性双跑，渲染有 golden 图，ECS 有工作计数门禁，编辑器有命令回放。
- **每一层可以独立并行**：编辑器可以远程、可以无头、可以被 CI 驱动；运行时可以 headless server。
- **代价**：没有「万物皆对象」的直觉；工具、脚本、序列化、复制、撤销，全部要在四层之间重新接线。

**一句话**：Prism 用分层真相拆开对象图，用契约换产品化工作量。

### 2.5 宪法对照表

| 宪法问题 | UE5 | Unity 6 | Godot 4 | Prism |
|---|---|---|---|---|
| 世界真相 | UObject 对象图 | GameObject/Component 托管对象 | Node 树 | ECS 表 |
| 身份 | UObject 指针 + 包路径 + FName | GUID（`.meta`）+ 路径 | NodePath + 资源 UID | Entity / LocalEntityId / StableGuid / PersistentId / StableTypeId / AssetId / StableId 分层 |
| 变更传播 | Tick + 委托 + 复制 | Update + 序列化 + Inspector | `process` + signal | change tick + observer + 依赖拉取 |
| 执行顺序 | Tick Group + Blueprint exec | PlayerLoop + 协程 | 树序 + `process`/`physics_process` | 阶段调度 + 固定步 + 子应用流水线 |
| 编辑期/运行期 | 同一对象图，PIE 复制世界 | 同一托管世界，进程内 | 同一 Node 树，编辑器也是 Godot 应用 | Document 与 Runtime 分离，BRP 协议（默认同进程） |
| 派生数据 | cook/DDC/IoStore | `.meta`/ArtifactDB/Addressables | `.import`/`.godot` | 派生契约 + 单一 Bake Kernel |
| 扩展单位 | Module/Plugin | Package | GDExtension/Node | crate + Plugin + RCC/WASM |
| 脚本语义 | Blueprint 命令序列 + Verse | C# 命令序列 | GDScript 命令序列 | RCC 因果程序（偏序 + 按需） |

---

## 3. 世界模型：ECS 作为唯一真相，是四台里最强的断言，也是最贵的

### 3.1 三家为什么保留对象图

不是他们不懂数据导向，而是对象图同时解决了五个问题：

1. **编辑器需要可选中、可撤销、可 diff 的稳定对象**：对象指针/实例 ID 是最自然的编辑身份。
2. **序列化需要可递归、可引用、可版本迁移的结构**：对象图天然支持。
3. **脚本需要「拿到一个东西，调它的方法」**：对象图是最直观的 API。
4. **GC 需要知道谁还活着**：对象图就是可达性图。
5. **资产引用需要「指向另一个资产里的某个子对象」**：对象路径是最自然的引用。

这五件事只要有一件没解决，ECS 就不能成为唯一真相。Prism 的答案是逐个用独立机制替代：

| 对象图解决的问题 | Prism 的替代 |
|---|---|
| 编辑器稳定身份 | `PersistentId`（确定性派生）+ Scene 模板 |
| 可 diff 的作者数据 | 属性级稀疏 override + 稳定字段 ID |
| 脚本拿对象 | `Entity` 句柄 + reflect 路径 + RCC `StableId` |
| 生命周期 | 显式 despawn + 代际索引 + 常驻档位 |
| 资产子对象引用 | `AssetId` + 稳定子资产引用 |

这套替代是否成立，取决于五件事能不能同时做到「不比对象图难用」。目前 Prism 在 ECS 本体上做到了 L3（970 个测试全绿、App 255 个全绿、RHI 51 个 Metal 全绿），在「编辑器稳定身份/属性 override」上做到了库级契约（`prism_scene` 的事务化 spawn、override replay、持久化 capture 都有实现），但在「脚本拿对象」和「资产子对象引用」上还没有生产闭环。**这是设计上最值得下注、交付上最需要补课的一层。**

### 3.2 Prism 的 ECS 不是「又一个 Bevy」

仓库文档明确写了三支柱：**Bevy 的人体工学 + Unity DOTS 的 16KiB chunk + flecs 的关系模型**，再叠 fiber 作业图、World Partition cell 流送、64-bit 原点、确定性回滚、GPU 常驻、反应式内核（`docs/prism_ecs_design_zh.md:73-140`）。

这个组合的**设计意图**是：既保留 Bevy 的 derive/系统参数推导/查询手感，又拿到 DOTS 的 chunk 局部性与 chunk 版本号跳过，再拿到 flecs 的一等关系（`IsA`、pair、通配、层级）。三家没有任何一家同时做到这三件事：

- UE 的 MassEntity 是「海量轻实体」的旁路，不是主世界；Actor/Component 才是主世界。
- Unity 的 DOTS 是「另一个世界」，和 GameObject 世界并行；不是默认。
- Godot 没有 ECS，Node 树就是世界。

**判定：这是「强度差」，不是「种类差」。** ECS 作为主世界，Bevy/flecs 已经证明可行；Prism 的增量是「把 AAA 能力层（流送/回滚/GPU 常驻/反应式）也塞进同一个 ECS」，而不是发明了 ECS。真正的风险在文档自己的 §22 里写得很清楚：dirty query 尚未证明严格 `O(change)`，高基数关系、并发写屏障、跨平台浮点确定性都还没有完整验收。**「成本 ∝ 变化量」是目标，不是既成事实。**

### 3.3 场景：作者态对象图，运行态列存

Prism 的 Scene 设计其实是四台引擎里对「作者要对象、运行时不要对象」这个矛盾回答得最完整的：

- **一切皆 scene**：level 是顶层 scene，prefab 是可嵌套 scene，variant 是「基体软引用 + override 薄 scene」。这借了 Godot 的统一模型。
- **三层 Template/Instance/Override**：Template 是只读模板，Instance 是模板 + 稀疏 delta，Override 是属性级稀疏修改。这借了 Unity 的 Prefab modifications。
- **列块 memcpy + COW + mmap 零解析**：实例化不是逐实体 spawn + 逐组件 insert，而是按 archetype 列块拷贝 + 一次性 remap；相同 prefab 的 N 个实例共享模板列。这是数据导向的实例化，三家都没有做到这个程度。
- **常驻三档（交互/流送/proxy）**：只有交互内容进 ECS，远景用 proxy/HLOD，流送内容按需物化。这借了 UE World Partition + HLOD。
- **稳定 PersistentId**：由模板 GUID + schema + 实例化参数确定性派生，保证实例化顺序、Entity 分配、override 重放可复现。

**判定：这是 Prism 设计里最接近「既新又能用」的一块。** 它不是简单抄 Godot（Godot 的 scene 是运行时树），也不是简单抄 Unity（Unity 的 prefab 仍在对象世界），而是把「作者态对象图」编译成「运行态列存计划」。如果这块做成，Prism 就同时拥有 Godot 的易用与 DOTS 的性能——这是三家都没做到的组合。

但目前它只做到「crate-local runtime contract」：文件 I/O、空间索引、proxy⇄ECS 执行、CAS/mmap 与 GPU 资源接线都不在 `prism_scene` 的职责内（`docs/prism_scene_design_zh.md:63-66`）。换句话说，**模型是对的，闭环没接。**

---

## 4. 身份：把身份拆成一个家族，是 Prism 最深的一刀

### 4.1 三家的身份都是「一种身份打天下」

- **UE**：`UObject*` 是主身份，包路径是持久身份，`FName` 是名字身份，`FSoftObjectPath` 是弱引用身份。四者都锚定在对象图上。
- **Unity**：`instanceID` 是运行时身份，`.meta` GUID 是持久身份，路径是给人看的身份。GUID 与路径双轨，历史上是事故来源。
- **Godot**：`NodePath` 是树内身份，资源 UID（Godot 4）是资源身份，`PackedScene` 是模板身份。三者都锚定在树/资源系统上。

这些身份的共同点是：**它们都回答「这个东西在哪」，而不是「这个东西是什么」**。一旦对象移动、重命名、复制、合并、回滚，身份就要靠外部规则修补。

### 4.2 Prism 的身份是一个家族，各回答一个问题

Prism 的身份不是「一类打天下」，而是**三层真相（仿真/作者/类型）各一套，再加内容与程序两套**。把它们放在一张表里，才能看清「拆开」到底拆了什么：

| 身份 | 属于哪层真相 | 回答的问题 | 生成方式 | 稳定性 |
|---|---|---|---|---|
| `Entity` | 仿真 | 「这一帧的哪个实例」 | 代际索引（index + generation） | 帧内稳定；`despawn` 后代际自增，槽位可复用 |
| `LocalEntityId` | 作者（模板内） | 「模板里的第几行」 | 模板内 u32 连续编号 | 模板内稳定 |
| `StableGuid` | 作者（模板） | 「这是哪个模板」 | 128-bit 模板 GUID | 跨构建/跨会话稳定 |
| `PersistentId` | 作者（实例） | 「作者指的是哪个实例」 | `hash128(GUID 链 ‖ local 路径)` | 跨实例化/存档/回滚稳定 |
| `StableTypeId` | 类型 | 「这是哪个类型/字段」 | 类型路径 + 版本的稳定哈希（Rust `TypeId` 跨编译不稳定） | 改名走映射表，不静默变 |
| `AssetId` | 内容 | 「这是哪份内容」 | 128-bit，写在 `.prism` 包内，路径不决定身份 | 移动/重命名不变 |
| `StableId` | 程序 | 「这是哪段 RCC 程序/哪个节点」 | `hash(def_contract_digest, author_anchor, canonical_structural_path)` | 移动/改名/改布局不变，复制生成新锚点 |

这些身份分别服务于：ECS 的运行时引用、Scene 的模板/实例引用、Reflect 的类型/字段寻址、Asset 的内容引用、RCC 的 memo/journal/热更新。它们之间通过显式映射连接，而不是靠一个万能指针。

一个容易被忽略的细节：**类型身份也是身份**。Rust 的 `TypeId` 跨编译不稳定，所以 Prism 用「类型路径 + 版本」的稳定哈希做 `StableTypeId`，改名必须走映射表。这是对象图引擎不需要操心、但 ECS + 热更新 + 存档迁移必须操心的问题。反过来，Prism 的反射默认路径仍是 `OnceLock` 懒构建 + 堆分配 `Vec`，设计 §24.1 的 const 零分配描述符只是**附加 derive 路径**，且只覆盖命名字段结构体（`pkg/prism_reflect/src/reflect.rs:18-22`、`static_info.rs:1-30`）。**「类型身份稳定」是设计，不是全量现状。**

**为什么这是范式级的：** 对象图引擎的所有复杂度，本质上都来自「一种身份要同时满足五种用途」。Prism 把身份拆开后，每一类用途都可以用最适合的结构：

- 运行时引用可以用代际索引，避免悬垂指针。
- 作者引用可以用确定性派生，避免「复制 prefab 后内部引用串台」。
- 内容引用可以用内容哈希，避免「移动文件后引用断」。
- 程序引用可以用结构路径，避免「改个显示名就丢 memo/状态」。

代价是：**每次跨层都要显式映射**。编辑器选中一个 Entity，要能反查到 PersistentId；资产加载一个 AssetId，要能映射到运行时 StableGuid；RCC 的一个 StableId，要能对齐到 ECS 的 Entity。这些映射表如果设计不好，会比对象图更复杂。Prism 的文档已经意识到这一点（`docs/prism_scene_design_zh.md:228-268`、`docs/prism_rcc_design_v2_zh.md` 的 `StableId` 定义），但生产代码还没有证明这些映射在规模下不炸。

**判定：真范式。** 这是四台引擎里唯一把「身份」当成一等设计对象的。它的收益是结构性的，风险是映射复杂度。

---

## 5. 变更与执行：从「每帧都算」到「按需求解」

### 5.1 三家的变更传播

- **UE**：Tick 遍历 + 委托/事件 + 复制系统。Actor 每帧 Tick 是默认，不想 Tick 要显式关；Blueprint 的 exec 线是作者手写的全序。
- **Unity**：`Update`/`FixedUpdate`/`LateUpdate` 由 PlayerLoop 调用；协程是时间切片；Inspector 改值直接写序列化对象，触发 `OnValidate`。
- **Godot**：`process`/`physics_process` 沿树传播；signal 是显式连接；`NOTIFICATION_*` 是生命周期钩子。

三家的共同点是：**变更传播是「推」的，顺序是「作者/引擎写死的」**。这带来两个后果：没事也要 tick（成本随规模），顺序错了就出 bug（作者要理解引擎内部）。

### 5.2 Prism 的两级变更模型

Prism 在 ECS 层用 **change tick + observer + 脏查询**：写入组件时打 revision，查询按 chunk 版本号跳过未变块，observer 按写入组件选候选。这是「推」的精细化，目标是把成本压到变化量，但文档自己承认尚未证明严格 `O(change)`（`docs/prism_ecs_design_zh.md:579-608`）。

Prism 在脚本层用 **RCC 的「拉」**：Cell 是纯数据方程，只有在被 Trigger/Effect 需求时才求值；依赖通过 `DepLog` 动态记录；依赖未变则 memo 命中；重算后输出相等则 early cutoff，不使下游失效。Effect 只有偏序约束，运行时用稳定排序线性化；热更新只换 epoch，在途调用继续持有旧 epoch。

这是 Prism 设计里**最像「新执行模型」**的部分。对比三家：

| 维度 | Blueprint | C#/GDScript | RCC |
|---|---|---|---|
| 执行单位 | exec 线（全序） | 语句（全序） | Cell/Effect（偏序） |
| 求值时机 | 事件驱动 | 每帧/事件 | 需求拉取 + memo |
| 依赖 | 作者连线 | 代码隐式 | `DepLog` 动态记录 |
| 热更新 | 替换实例/重编译 | domain reload/重编译 | epoch 切换，不打断帧 |
| 确定性 | 弱（浮点/顺序） | 弱 | `Exact/Seeded/Statistical` 分级 |
| 外部副作用 | 直接调用 | 直接调用 | Effect + 幂等键 + journal |

RCC 的血缘很清楚：Salsa/rust-analyzer 的 revision + memo + early cutoff，Erlang/OTP 的双版本热加载，Temporal 的确定性重放 + Saga，Houdini 的依赖图按需 cook，Verse 的持久状态 + 能力边界。它不是凭空发明，而是把这几条线的机制**统一到一个运行时语义层**，并且明确「不建新脚本语言、不建 `prism_script`」。

**判定：真范式，但未证。** 它的风险不在设计，而在可用性：作者能不能理解「偏序」？调试器能不能显示「为什么这个 Cell 没重算」？性能能不能在百万实体上稳定？这些都没有生产证据。更硬的事实是：**RCC 本体目前 0 行代码**，它的载体 `prism_visual_scripting` 有 16,832 行/147 个测试（SlotVM 与图编译器），但 0 个正常依赖者，WASM 宿主还是 `#[cfg(test)]` 伪宿主。**它是 Prism 最锋利的矛，也是最先会断的矛。**

### 5.3 固定步与子应用流水线

Prism 的 App 设计借 Bevy 的插件/调度、UE/Unity 的 tick 组、Fix-Your-Timestep 的定步 + alpha 插值，再加子应用流水线（仿真/渲染错帧重叠）和可换 Runner（`docs/prism_app_design_zh.md:53-100`）。这部分**不是范式创新**，是「把三家已经验证过的东西组合得更完整」：固定步长 + 死亡螺旋熔断 + 子应用并行 + headless server，四家都有对应物，Prism 的组合更干净，但没有改变执行模型的种类。

**判定：强化，不是新范式。** 它的价值在于「确定性心跳」是回滚网络和编辑器回放的地基；如果这块不稳，RCC 的 `Exact` 和 Scene 的确定性实例化都没有意义。

### 5.4 决策运行时：把「状态机」从 AI 专用升成通用内核

Prism 的 `prism_state_tree` 是一个容易被漏掉的差异点。它的构成性设计是：

- **一份不可变计划被 N 个实例共享**：`TreeDef` 编译成 `TreePlan`（不可变、扁平、带版本），实例只持活跃路径/游标/实例帧 blob，`Arc` 共享。
- **双运行时同树共存**：`CursorRuntime` 语义完备（适合复杂个体 AI/流程），`BatchRuntime` 按节点走 SoA 批处理（适合万级同构代理），按实例 LOD 切换。
- **形式语义先行**：Harel/SCXML 的正交并行区域、深浅历史、run-to-completion 微步、LCA 退出/进入、事件定容环、结构性写全部走延迟命令队列；取定规则全序 `(priority ↑, 声明序 ↑, 源深度 ↓)`，每实例种子 RNG，`ReplaySafety` 三档编译期标注。
- **通用而非 AI 专用**：同一执行器承载 AI、玩法流程、动画状态机、UI 流程；不设独立行为树系统，BT 的有用语义由「候选/触发/重入」+ 三态覆盖吸收。

对照三家：UE5 的 StateTree（`UStateTree` + Schema/Context）**主用于 AI**，也可通过 `StateTreeComponent` 挂到非 AI Actor，但 Schema/Context 仍偏 AI 语境；Unity 的对应物是动画专用 Animator Controller，通用行为靠第三方 BT/FSM（Unity 6 有 Behavior 包，但不在内核调度里）；Godot 没有通用内建状态机，`AnimationTree` 只管动画，决策只能写在脚本里。

**判定：范围扩展（scope extension），不是新执行语义。** 状态图/SCXML 是成熟范式，Prism 的创新在「通用化 + 双运行时 + 把决策纳入确定性/网络/回滚契约」。它比 RCC 更容易落地（语义成熟、作者有 StateTree/BT 心智），但也更容易被当成「又一个状态机」——它的价值取决于双运行时是否真的同语义，以及 BatchRuntime 在万级代理上是否真的省。

---

## 6. 渲染：帧图是同一范式，Prism 的增量在构图事务与声明层；真正差的是底座

### 6.1 四家的渲染编排

| | UE5 | Unity 6 | Godot 4 | Prism |
|---|---|---|---|---|
| 帧图 | RDG：瞬态资源、pass 剔除、屏障、异步计算、并行翻译 | SRP RenderGraph：资源池、import、NRP 合并 | `RenderingDevice` 显式 API，无自动帧图；`CompositorEffect` 手动 | 声明式 pass → 编译期推导依赖/别名/屏障/队列 → 不可变执行计划 |
| 虚拟几何 | Nanite（meshlet/cluster 层级 + 软光栅） | 无 | 无 | 有 clusterizer + QEM LOD + cut 求值，但 `ClusterHierarchy` 节点表 0 个构造点——「有 cut 无 DAG」 |
| 实时 GI | Lumen（surface cache + radiance cache + HWRT/SDF） | HDRP SSGI/光追 GI | SDFGI/VoxelGI | 设计有 SSGI/ReSTIR/surface cache/DDGI，缺 far-field/多跳/leak 抑制 |
| 阴影 | VSM（虚拟页表 + 缓存） | 级联/光追 | 级联 | 设计有 VSM 页表，GPU 失效/常驻未接；默认无 shadow pass |
| 材质 | Substrate（分层 slab） | Shader Graph/HDRP | ORM/自定义 | OpenPBR über 参数块 + 材质图（authoring 未接） |
| 上采样 | TSR | DLSS/FSR/XeSS | FSR | 设计有时域超分内核，未接；基线只有双线性 |
| 光追 | HWRT/Lumen/Path Tracer | HDRP 光追 | 无 | 光追服务未接线，无 BLAS/TLAS 构建 |

### 6.2 Prism 的帧图：强度，不是种类

Prism 的帧图要分两层看，混在一起就会得出错误结论。

**下层：pass 编译器——同范式里更严格的重写。** `prism_render_graph/src/compile/` 的 cull→schedule→lifetime→alias→barrier 五段都是真实现，每段有独立单测：cull 从 present/side-effect/never-cull 反向可达；schedule 用 SSA + Kahn（`BTreeSet::pop_first`，确定性来自数据结构而非排序补丁）；alias 是 first-fit、256 字节对齐；barrier 用状态三元组 replay。构图还是事务性的：`let mut staged = graph.clone()`，全表校验通过才 `*graph = staged`，失败不消耗 PassId、不丢已有依赖（`codegen.rs:235,283,435-495`）。这是全仓质量最高的代码之一，也是相对 UE RDG/Unity SRP 的**真实增量**（两家都没有「失败后图仍可用」的语义）。

但它同时是「算而不做」的典型：别名只算出 `heap_size`，执行端对每个 transient 各自 `create_texture`（`graph.rs:1483`）；`queue_batches` 只进元数据，执行仍是单 command buffer 单次 submit；`parallel` feature 全仓无人启用；`compile()` 每帧重跑。至于文档当卖点的「从声明生成 ABI/bind-group/pipeline」——那三个契约是 `&'static` 手工常量，除 re-export 外零消费者，不校验 shader 反射、pipeline layout 或 bind group。**「声明即契约」在 pass 层目前更接近「声明即注释」**；真正被断言验证的只有两处：前向声明逆序会变成真 hazard（order=[1,0] + 屏障 + waits_for），以及 23 个后处理 pass 的线性链（无 fan-out、无版本分叉）。

**上层：RenderFabric——「声明即契约」真正落地的地方。** `pkg/prism_render_architecture/src/render_fabric/` 有 18,490 行、27 个消费者。它把「语义声明（FeatureCatalog，含硬需求闭包）→ 确定性选择 → 冻结的 RenderFabricFrame → 帧图排序」显式切开，并校验 `HistoryNotPersistent`/`ForeignSelection`/`MultipleWriters`/`MissingSelectedPass`/`DuplicateActivePass` 等；模块自述明确「只做声明降级，不做图编译器」，排序仍交给帧图。这是比 pass 编译器更值得记的设计，也说明 Prism 的声明式主张不是空壳——**只是文档把卖点放在了薄的那一层**。

**判定：同范式强化 + 两个真增量（构图事务性、Fabric 声明层），不是渲染范式革命。** Frostbite FrameGraph、UE RDG、Granite、Unity SRP 都已证明「声明式帧图 + 自动屏障/别名」可行；Prism 的增量是「事务化 + 把语义选择与排序切开」，这更像编译器工程，而不是换了渲染的定义。且 UE 的 RDG 已跑十年、被大量 3A 验证，Prism 的帧图连一帧生产画面都没有——把「设计更严格」说成「渲染更强」，是本文最需要拒绝的话术。

### 6.3 渲染的真正差距不是帧图，是底座与内容

Prism 渲染差距文档列了十条最要命的差距，前四条都不是帧图：

1. 没有单一可运行的渲染基线（消费者 0）。
2. 实际出图仍是 Bevy/wgpu，能力上限由 wgpu 决定。
3. RHI 是自研 `no_std + alloc`、无 `unsafe` 的抽象（这点比 UE 的巨型 C++ RHI 更可测），但唯一真实后端是 wgpu + Null，能力上限被锁死：没有 mesh shader、work graphs、sparse residency、bindless tier-2、console 后端、PSO 预缓存控制；`backend/mod.rs` 自述「Prism runs on exactly one backend」。
4. 虚拟几何缺「生产端」：有 clusterizer（1,028 行）+ QEM LOD 链（522 行）+ DAG cut 求值器，但 `ClusterHierarchy::new(nodes, roots)` 的节点表由外部传入、全仓 0 个构造点——**有 cut 无 DAG**；缺的是 group 层级生成与边界保持。

这四条是**底座级**的，不是「再写几个 pass」能补的。Nanite 的难点在构建器不在光栅器；Lumen 的难点在 far-field/多跳/leak 抑制不在 SSGI；VSM 的难点在 GPU 侧失效与常驻不在页表。Prism 的设计文档对这些难点有认识，但代码只做到了「内核级完备、系统级空缺」。

**所以，渲染这一项的结论是：** Prism 的帧图设计值得学，但它的渲染产品离 UE5 不是 30%，而是「一个完整的可运行、可度量、可退化、可内容驱动的闭环」。这句话是仓库自己的差距文档说的，不是本文的刻薄。

---

## 7. 资产与派生数据：Prism 最「不像游戏引擎」的一项设计

### 7.1 三家的资产管线

- **UE**：`.uasset`/`.umap` 是对象图序列化；cook 把编辑态资产转成平台态；DDC（Derived Data Cache）缓存派生结果；IoStore/pak 是运行时容器。DDC 有 key，但 key 的构成、确定性等级、失效规则是引擎内部实现，不是对外的契约。
- **Unity**：`.meta` 旁车保存 GUID 与导入设置；`Library/ArtifactDB` 缓存导入产物；Addressables 管运行时加载；平台变体由 importer 处理。身份与设置分居两处，移动/复制要 `.meta` 跟着走。
- **Godot**：`.import` 旁车 + `.godot/imported` 缓存；资源 UID 管引用；导入器简单直接，但没有「派生数据契约」这一层。

三家的共同点是：**派生数据是引擎的私事**。美术/TA 不需要知道 mip 是怎么来的，程序也不需要为缓存键负责；代价是「同输入不同输出」时很难定位，跨机/跨版本复现要靠引擎自己保证。

### 7.2 Prism 的派生数据契约

Prism 把派生数据变成**一等公民**，每项必须登记五元组（`docs/prism_derived_data_contract_zh.md:11-38`）：

| 字段 | 作用 |
|---|---|
| 输入集合 | 该派生实际读取的全部输入；未声明访问 = 可重复性违规 |
| 键材料 | 参与 `ArtifactKey` 的成分；禁时间戳/随机/绝对路径/机器状态 |
| 失效触发 | 源变/设置变/内核版本/Profile/Schema/上游 Artifact 变 |
| `DerivationClass` | `OfflineShipped` / `OfflineEditorOnly` / `RuntimeDerived` / `DriverLocal` |
| 确定性等级 | `Byte Reproducible` / `Deterministic-not-byte` / `Best-effort` |

再加一条硬约束：**禁止第二实现**——同一份派生数据的离线路径与运行时路径必须指向同一个 Bake Kernel；任何文档里出现「烘焙期/预计算/离线生成」但未登记，视为契约缺口。

登记表已经列了 A1–A13（纹理/mesh/材质/shader/动画/音频/OMM/SDF/Scene/毛发/布料/玩法数据）、B1–B9（GI/导航/SDF/HLOD/PCG/地形/物理缓存/变换/破碎）、C1–C9（运行时派生）、D1–D2（驱动本地），并明确 E1「Lumen 式实时 GI 主路径不产派生数据」。

**这是四台引擎里唯一把「派生数据治理」写成宪法的。** 它的参照系不是 UE/Unity/Godot，而是 Bazel/Nix 那套「内容寻址 + 可复现构建 + 显式依赖」的工程传统。它解决的问题是真实存在的：3A 项目的 cook 时间、跨机不一致、patch 差分、DDC 污染，本质上都是「派生数据没有契约」。

但它的代价同样真实：

- **工具链必须跟上**：每个 importer 都要声明输入/键/失效；每个新特性都要登记；否则契约就是纸面文章。
- **美术工作流会变**：没有 `.meta` 旁车意味着身份在包里，移动/复制/外部工具同步都要走引擎的 API；这对 DCC 往返是挑战。
- **运行时派生要证明**：`RuntimeDerived` 与离线同内核的对拍，比离线双跑难得多。

**判定：真范式（治理层），但只在资产域落地。** 资产管线是全仓唯一 L4 的链路（`asset_build_cli` 15 子命令，e2e 1 passed），但编辑器不消费资产容器，运行时也只走到 `load_scene_template`，没有后续渲染/物理闭环。**契约是对的，闭环是断的。**

---

## 8. 编辑器：Document 真相分离，这是 Prism 最容易被低估的一刀

### 8.1 三家的编辑器都是「引擎的一部分」

- **UE**：编辑器是一个巨大的进程内应用，直接操作 UObject 世界；PIE 复制一个世界来跑；编辑器扩展用 Slate/UMG，和运行时共享类型系统。强在「所见即所得、调试器/细节面板/蓝图/Sequencer 全打通」，重在「编辑器即引擎，启动慢、耦合深、远程/无头困难」。
- **Unity**：编辑器是 C# 进程内应用，Inspector 直接改序列化对象；扩展用 EditorWindow/ScriptableObject；domain reload 是长期痛点。强在「上手快、生态大」，重在「编辑器与运行时同构，远程/CI 弱」。
- **Godot**：编辑器自己就是一个 Godot 应用，用同一套 Node/Scene/资源系统；这是四台里「自举」最彻底的。强在「一致、轻、可改」，重在「AAA 规模工具链弱」。

### 8.2 Prism 的编辑器：Document 是唯一编辑真相，运行时只是被观测者

Prism 的核心契约是：

> 编辑器 = 对 Document 的命令流 + 对 Document 的响应式视图 + 对 Runtime 的解耦协议。

十条设计规则（D1–D10）都围绕这个契约：一切编辑皆 Command、反射驱动 UI、贡献点、运行时解耦/跨进程 BRP、成本 ∝ 变化、可回放、非阻塞、规模无关、非破坏式、DCC 往返无损（`docs/prism_editor_framework_design_zh.md:62-110`）。

这里的范式点不是「编辑器跑在另一个进程」，而是**编辑真相与运行真相的所有权分离**。进程拓扑只是可选部署：

- 编辑器不持有运行时世界，只持有 Document（作者态数据）。
- 运行时世界对编辑器是「只读观测 + 命令提交」，不是「可随手改的对象图」。
- 撤销 = 命令逆重放；协同 = 命令广播；自动化 = 命令脚本；CI = 命令回放 + 黄金断言。四者同机制。

这三条是 UE/Unity 做不到的：它们的编辑器直接持有 UWorld/场景对象，撤销与协同必须围着对象图长出来。至于「编辑器是否远程」，是这条真相分离的自然延伸，不是范式本身。

这个设计更像 VS Code / Figma（前端 + 语言服务器/渲染服务）而不是 UE/Unity。它的收益是：编辑器崩溃不拖垮运行时、远程协作天然、CI 可以无头验证编辑操作、PIE 不需要复制整个世界。它的代价是：**协议要设计好**（命令粒度、延迟、冲突、回滚），**UI 要自己重建**（Loom 33 个 crate、12.9 万行、2,449 个测试），**调试体验要重新发明**（不能直接拿运行时对象看）。

但必须马上补三句冷水，否则会把「接口设计」误读成「部署形态」：

1. **默认不是远程，而是同进程零拷贝。** 远程文档的 API 草图默认 `InProcess::shared()`，TCP 只是可选；同进程零拷贝还明确绕过不可信边界。默认形态与 UE/Unity/Godot 的进程内编辑器没有区别。
2. **远程协议拒绝结构编辑。** 远程创建/删除实体、增删组件、向缺失组件 `SetComponent` 均被明确拒绝，结构修改必须由宿主在 barrier 内执行、再经 snapshot/delta 观察。所以远程能力实际是「远程 Inspector（字段读写/订阅）」，不是「远程搭场景」。
3. **没有第二个可运行的 runtime。** `RuntimeBridge` 当前只带 `LoopbackRuntimeAdapter` 与子进程 fixture，文档自己说「不是 Prism 场景运行时实现」；原生 smoke 15 秒超时、呈现帧/原生输入均为 0。

**判定：真范式（架构层），但部署形态尚未兑现。** 编辑器能开窗、出 3 帧、有 outliner/inspector/content browser/gizmo/GPU picking；然而它自带迷你渲染器、0 处引擎渲染插件引用，timeline/graph/prefab/profiler 等面板在二进制里不可达，`remote`/`collab` 零正常依赖者。**设计是「次世代」，交付是「demo」。**

### 8.3 为什么远程编辑器很难，但值得

UE/Unity 的进程内编辑器不是因为他们没想到远程，而是因为**对象图的编辑需要低延迟、强一致、可撤销**。把编辑器推到进程外，就要解决：

- 命令的幂等/可逆/冲突（Prism 用 Command/Transaction 回答）。
- Document 的增量同步（Prism 用响应式视图 + 脏传播回答）。
- 运行时状态的只读观测（Prism 用 BRP 回答）。
- 大世界数据的流送（Prism 用 World Partition/OFPA 回答）。

这四件事任何一件做不好，远程编辑器就会比进程内更难用。Prism 的设计文档对四件事都有回答，但 `remote` 9,950 行、`collab` 3,608 行、`domains` 4,266 行都是零正常依赖者。**这一刀的方向是对的，但刀还没有落到产品上。**

---

## 9. 脚本与扩展：RCC 是四台里唯一的「新执行语义」

### 9.1 三家的脚本

- **UE**：C++ 是性能/引擎层，Blueprint 是反射式 VM（exec 线 + 数据线），Verse 是 UEFN 的新语言（持久状态、回滚、能力边界；截至 UE 5.8 仍未进入主引擎）。Blueprint 的优点是「美术能写、调试可视」，缺点是「二进制资产不可合并、nativization 语义漂移、黑盒性能」。
- **Unity**：C# 是主语言，Burst/Jobs 是性能路径，Visual Scripting 是边缘产品。C# 的优点是生态/工具/表达力，缺点是 GC/domain reload/热更新难。
- **Godot**：GDScript 是主语言（易学、与引擎深度集成），C# 是可选，GDExtension 是原生扩展。GDScript 的优点是「像 Python、改完即跑」，缺点是性能/类型系统/大型项目组织。

三家的脚本都是**命令序列**：程序计数器 + 语句 + 调用栈。热更新要么替换实例（Blueprint），要么重编译/重载域（C#/GDScript）。

### 9.2 RCC 换了语义单位

RCC 不是语言，是**运行时语义层**：作者声明 Cell（纯数据方程）、Effect（带能力/幂等/预算的外部效应）、StateCell（宿主拥有的跨帧状态）、Trigger（需求根）、Constraint（偏序约束）。执行不是「从头跑到尾」，而是：

```
Trigger.fire
  → demanded roots
  → pull Cell 闭包
  → DepLog / memo / early cutoff
  → 生成 Effect 实例
  → 求解偏序约束
  → 并行执行合法 group
  → 按稳定线性化顺序 commit journal
  → revision + 1
```

这套语义的直接好处：

- **没事不算**：没有 Trigger 需求，Cell 不更新；依赖没变，memo 命中。
- **顺序可证**：Effect 只有偏序，稳定线性化保证确定性；`Exact` 程序在所有执行形态下输出相同。
- **热更新不打断帧**：只换 epoch，在途调用持旧 epoch。
- **外部副作用可恢复**：每个 Effect 有幂等键 + journal，恢复时先查 journal。
- **多后端同语义**：T0 Slot VM/T1 Fused/T2 Specialized/T3 AOT/T4 WASM/T5 SoA Batch，都是同一语义的不同 lowering，不是六套语言。

这跟 Blueprint/GDScript/C# 的差别不是「语法更好」，而是「执行模型不同」。最接近的是 Verse（持久状态 + 回滚 + 能力边界）和 Salsa（revision + memo + early cutoff），但 Verse 是语言 + UEFN 运行时，Salsa 是编译器增量框架；RCC 想把两者 + Erlang 热加载 + Temporal 确定性重放合成一个**宿主无关的因果程序层**。这是四台引擎里唯一真正的「新执行语义」。

**判定：真范式，但风险最高。** 原因不是设计不完整，而是：

1. **作者认知成本**：偏序、memo、epoch、能力，对美术/策划是全新心智模型；Blueprint 的成功恰恰是因为它把「顺序」画出来了。
2. **调试可观测性**：命令序列可以单步；依赖图只能「解释为什么没算/为什么算了」，需要全新的调试器。
3. **性能证明**：DepLog 的记录开销、memo 的内存、稳定线性化的排序成本，在百万实体上是否可接受，没有任何生产数据。
4. **生态**：没有语言生态、没有第三方库、没有教程；Rust 节点对策划门槛极高，WASM 是唯一希望，但宿主还是伪的。

还有一个必须先说清的事实：**RCC 本体目前是 0 行代码。** `pkg/prism_visual_scripting/src/` 下没有 `rcc/` 目录，`grep -ril rcc pkg --include=*.rs` 只有 4 处命中且全是 `arccos` 假阳性；设计里规划的 `rcc/{build,verify,diff,manifest}.rs`、`memo/`、`execution/`、`lower/`、`explain/` 都不存在。它的载体 `prism_visual_scripting` 有 16,832 行/147 个测试，那是 SlotVM 与图编译器，不是 RCC。更麻烦的是设计自身有一处语义冲突：RCC 说进入现有 `Graph→ExecutionPlan→SlotProgram`，而 T0 语义基准就是 SlotVM——同一份设计里既有「按需求值的因果闭包」，又有「每 impure 节点一个 block 的命令式 VM」，两套语义如何共存没有可执行答案。

**结论：RCC 是 Prism 最可能成为「次世代」的东西，也是最可能停留在论文里的东西。** 它需要的不是更多设计，而是一个 5 分钟的垂直切片：一个角色、一个技能、一个 UI 流程，用 RCC 写，和 Blueprint/GDScript 对比开发效率、运行延迟、热更新体验。没有这个切片，RCC 就只是「语义上很漂亮」。

### 9.3 扩展模型

| | UE | Unity | Godot | Prism |
|---|---|---|---|---|
| 扩展单位 | Module/Plugin | Package | GDExtension/Node | crate + Plugin + RCC/WASM |
| 语言 | C++/Blueprint/Verse | C#/Burst | GDScript/C#/C++ | Rust/WASM/图 |
| 热更新 | Live Coding/Blueprint 实例替换 | domain reload（6.6 Fast Enter Play Mode 缓解） | GDScript 重载 | epoch 切换（RCC） |
| 沙箱 | 无（原生插件全权限） | 无 | 无（GDExtension 全权限） | WASM + capability（设计） |

Prism 的扩展模型在「沙箱 + capability + 热更新」上是设计最完整的，但同样没有生产证据；WASM 宿主的 `impl WasmHost` 还在 `#[cfg(test)]` 下（`pkg/prism_visual_scripting/src/wasm.rs:311`）。

---

## 10. 其余子系统：物理/音频/动画/世界/网络/UI

这一节必须短，因为结论很简单：**Prism 在这些域是「重写/跟随」，不是「范式创新」。**

### 10.1 物理

- **UE**：Chaos（破坏、布料、流体、车辆），与对象图/网络/动画深度集成。
- **Unity**：PhysX/Havok 集成 + DOTS Physics（另一套）。
- **Godot**：GodotPhysics/Jolt，节点式碰撞体。
- **Prism**：统一 XPBD 求解器 + 多求解器插槽 + 全物态双向耦合 + GPU 持久化管线（`docs/prism_physics_design_zh.md`）。CPU 侧是全仓完成度最高的子系统：`prism_physics_core` 506 个文件 / 173,520 行，8 种 shape、narrowphase、raycast/shapecast、9 类 joint、CCD，`.rs` 内 3,133 个 `#[test]`。但 `physics_ecs` 的 Plugin 唯一消费者是 `render_app`，且 optional `default=[]`；运行时从不 step，GPU parity 只能记 skipped。

**判定：实现是跟随（B+），设计够构成性但未证。** XPBD 不是新范式（NVIDIA/PhysX/Flex 都做过）；但「一套 XPBD 覆盖刚体/软体/布料/流体，且全物态双向耦合」在三家里确实没有等价物——UE 是 Chaos 刚体 + 独立布料/破碎，Unity 是 PhysX + 独立布料。C-content 的独立取证把这条列为「两处真范式差异」之一，本文把它放在「强化/跟随」是因为**运行语义未验证**：GPU 只能记 skipped，运行时从不 step。**按最严标准它还不够格，按设计标准它够格。**

### 10.2 音频

- **UE**：MetaSounds/Quartz，节点图 + 采样精确调度。
- **Unity**：内置 AudioSource + FMOD/Wwise 集成。
- **Godot**：AudioStreamPlayer + bus 系统。
- **Prism**：33 个 crate / 240,935 行，`prism_audio_core` 有 942 个单测 + 47 个 doctest；统一实时渲染图（Kahn 拓扑、环检测、每 port 预分配、三缓冲 epoch）、planar 缓冲、单 RT 回调零锁零 `unsafe`、`prism_audio_rt` 的 `swap_graph→drain_commands→render` 是真闭包。但整条链没有被任何 App 运行闭包接入：0 处 `add_plugins`，3D 只到「方位 pan + 线性衰减」，HRTF 没有 `impl AudioNode`。

**判定：跟随，工程质量 A−，集成 L0。** 这是「重写一遍，并且写得很认真」，但范式=否：语义仍是标准 DSP 图，没有改变「谁是真相、何时提交」。

### 10.3 动画

- **UE**：AnimGraph/Control Rig/Sequencer，行业最强之一。
- **Unity**：Mecanim/Playable/Timeline。
- **Godot**：AnimationPlayer/AnimationTree。
- **Prism**：**引擎侧不存在**。`pkg` 内 `AnimationPlayer|AnimationClip` 命中 0，无 `prism_animation` crate；设计文档自标 v0.1「设计阶段，未进入编码」，且依赖名单仍是 `bevy_ecs/bevy_math/bevy_tasks/bevy_asset/bevy_transform/bevy_render`。仓库里只有上游 `crates/bevy_animation`（5,526 行）与 examples；另有 TAA motion、`math_gpu/src/skinning`（268 行）、UI anim。

**判定：L0，致命缺口。** 没有动画运行时，就没有 AAA 角色；没有角色，就没有垂直切片；没有垂直切片，上面所有范式讨论都无法被内容验证。这是比「渲染没出帧」更被低估的缺口。

### 10.4 世界/流送/网络

- **UE**：World Partition/Level Instance/HLOD/OFPA + Iris 复制，已在大世界产品中验证。
- **Unity**：Addressables/Scene streaming + Netcode for GameObjects。
- **Godot**：场景切换/资源加载，无 AAA 级流送。
- **Prism**：World 设计覆盖 cell⇄scene 映射、流送 VM、常驻档位、HLOD、持久化事务日志、PCG、侵蚀/破坏/生态，设计完整；代码 `grep 'impl Plugin' pkg/prism_world*` = 0，算法真、闭环假。Network 设计覆盖可靠 UDP/QUIC、AOI、服务器网格、rollback/reconciliation、lag compensation，但没有生产 tick/出站。

**判定：跟随 + 设计完整，交付 L2。** 「世界是 scene 的空间组织层，非内容真相」这个定位是对的，但没有任何一个世界系统进 App。

### 10.5 UI

- **UE**：UMG/Slate，成熟但重。
- **Unity**：uGUI/UI Toolkit。
- **Godot**：Control 节点，轻量好用。
- **Prism**：Loom 33 个 crate / 129,352 行 / 2,449 个测试（完成度审计的另一口径为 34 crate/121,756 行），编辑器内闭环 15/34（Element→layout→DrawList→wgpu），19 个 UI crate 零生产消费者；文本只有 FiraMono 等宽子集，无 CJK/复杂排版。

**判定：跟随，编辑器内可用。** 自研 UI 是必要的（远程编辑器需要），但没有 CJK 就是不可用。

---

## 11. 平台、生态与内容规模：决定性的差距

| | UE5 | Unity 6 | Godot 4 | Prism |
|---|---|---|---|---|
| 主机 | PS5/Xbox/Switch 全支持 | 全支持 | 社区/第三方 | 无主机后端 |
| 移动 | 支持 | 最强 | 支持 | 设计有档位，无验证 |
| DCC 往返 | FBX/USD/等 | FBX/等 | glTF/等 | 设计 D10，无 importer 产品 |
| 资产生态 | Marketplace/Quixel | Asset Store | Asset Library | 无 |
| 中间件 | Wwise/FMOD/Havok 等 | 同 | 少 | 自研/无 |
| 教育/社区 | 大 | 最大 | 开源社区 | 无 |
| 已发行 3A | 大量 | 大量 | 少量 | 0 |

这张表不需要解释。**Prism 的设计再自洽，也不能替代「有没有人用它做出过东西」。** UE 的护城河不是 UObject，是二十年积累的工具链、主机认证、中间件、教材、人才池、资产库；Unity 的护城河是最大的移动生态与上手速度；Godot 的护城河是开源与可改性。Prism 目前没有任何一条护城河，只有一张设计图。

还有一个更基础的身份问题：仓库根包仍叫 `bevy`（`Cargo.toml:2`，`version = "0.20.0-dev"`），`crates/` 下 62 个 `bevy_*` 旧上游 crate 未删；没有 crates.io 发布身份，也没有安装器。**「Prism 引擎」目前是 monorepo 里的一个目标，不是外部可消费的产品。** 这决定了它连「被第三方试用」的入口都还没有。

---

## 12. 硬伤与记分卡

### 12.1 先看八条硬伤

范式分析容易让人上头，所以先把「就算设计全对也绕不过去」的八条硬伤摆在前面。每条都有代码/文档锚点，不是态度。

| # | 硬伤 | 证据 | 为什么致命 |
|---|---|---|---|
| 1 | **没有自己的产品 shell** | 仓库只有 3 个 `[[bin]]`：`prism_runtime`（null RHI + 默认 1 帧 headless Gate A，`main.rs:1-5`）、`prism_editor_app`（自带迷你 wgpu 渲染器）、`prism_asset_build_cli`（离线 CLI）。且 `prism_runtime` 对 `prism_app` 不传任何 feature（`pkg/prism_runtime/Cargo.toml:11`），multi_thread/pipelined/determinism/diagnostic 全未启用 | 没有把引擎渲染/ECS 真正跑起来的 shell，就没有内容验证；大量「已落地」机制从未被启动器执行过 |
| 2 | **仓库身份仍是 Bevy fork** | 根包 `name = "bevy"`、`version = "0.20.0-dev"`（`Cargo.toml:2`）；`crates/bevy_*` 62 个旧上游 crate 未删；无 crates.io 身份/发布渠道 | 第三方无法 `cargo add`，生态为零；「Prism 引擎」目前是仓库内的一个目标，不是可消费的产品 |
| 3 | **设计数字普遍未验收** | scene §25 明写「本设计数字均为 target」；ECS 自承未证明严格 `O(change)`；App M3–M6 仍标 🚧 | 所有性能承诺都是目标值，不能当现状引用 |
| 4 | **文档系统性超前于代码** | Reflect 的 const/零分配 `StaticTypeInfo` 只是附加 derive，默认仍是 `OnceLock` + 堆；设计 `TreePlan` ↔ 代码 `TreeDef`/`Plan` 命名漂移 | 读者会把「设计里写了」误当成「代码里有」 |
| 5 | **「列块 mmap 零解析」在映射路径上已达成，但覆盖面有限** | PRST 列已能借用（`TemplateView`），runtime bridge 于 2026-12-31 对 raw/恒等窗口映射载荷直接借用并给出页对齐指针证据；压缩 chunk、低 schema 迁移、非映射后端仍回退 owned 并计数；reload diff 仍按整 archetype group 保守标记 | 支点已上，但压缩载荷与非映射后端的冷加载仍是「解码 + 拷贝」，且行级 diff 缺失使大组局部改动仍整组标脏 |
| 6 | **契约把最难的部分推给「上层基座」** | scene 只做实例化/卸载/覆盖，何时/在哪/按什么预算触发归世界系统；proxy⇄ECS、空间索引、CAS/mmap、GPU 上传都不在 crate 内 | 大世界主张目前是接口，不是实现 |
| 7 | **无托管脚本/热重载语义** | 只有 `prism_wasm`（wasmtime 37 + WASI p2），`prism_visual_scripting` 0 正常依赖者，WASM 宿主在 `#[cfg(test)]`；无 C#/Lua 级脚本、无 GC | 与 Blueprint/C#/GDScript 是生态级差距，不是功能级 |
| 8 | **验证口径脆弱 + 覆盖不均** | 测试数多为 crate 内 `#[test]` 静态计数；`prism_settings` core 仅 23 个测试；无端到端 demo、无基准回归、无跨平台证明；硬件测试默认静默 skip、CI 不设 `PRISM_REQUIRE_GPU` | 「47,661 个测试」不等于「引擎能跑」；测试海量与船没下水可以同时为真 |

> 补充：Inspector 级反射编辑并非缺失，但也未闭环——`prism_ui_inspector`（4,065 行）+ `prism_editor_reflect`（77 测试）存在面板数据层与路径/校验逻辑，但没有任何编辑器 shell 二进制把它们跑到屏幕上。**有代码、无产品**，是 Prism 当前大多数子系统的共同状态。

### 12.2 记分卡

> 符号：● 强 / ◐ 部分 / ○ 弱或缺失。**左列是「设计宪法」，右列是「当前交付」；两者必须分开读。** 评分是作者判断，不是精确测量。

| 维度 | UE5 | Unity 6 | Godot 4 | Prism 设计 | Prism 交付 |
|---|---|---|---|---|---|
| 世界模型一致性 | ◐（对象图 + 旁路数据） | ◐（两套世界） | ●（树统一） | ●（ECS 唯一真相） | ◐（ECS L3，场景/渲染未接） |
| 作者易用性 | ●（细节面板/蓝图/Sequencer） | ●（最易上手） | ●（概念最少） | ◐（设计完整，工具未成） | ○（demo 级） |
| 运行性能上限 | ● | ◐（GC/托管） | ○（对象粒度） | ●（chunk/列存/GPU） | ◐（库级，无产品） |
| 确定性/回滚 | ◐（网络复制强，回滚弱） | ◐（DOTS 有，主世界弱） | ○ | ●（设计完整） | ◐（ECS 有，未联合验收） |
| 渲染特性 | ●（Nanite/Lumen Lite/VSM/TSR/Substrate/MegaLights） | ◐（HDRP 强，无虚拟几何） | ○（基础） | ◐（设计有，实现内核级） | ○（0 生产帧） |
| 渲染可编排性 | ●（RDG） | ●（SRP RenderGraph） | ○（手动） | ◐（五段编译真实现，执行端丢弃收益） | ◐（构图事务真，产品 0 pass） |
| 资产可复现 | ◐（DDC 内部） | ◐（ArtifactDB 内部） | ○（简单） | ●（契约 + 单一内核） | ◐（CLI L4，编辑器不消费） |
| 编辑器架构 | ◐（强但单体） | ◐（强但单体） | ●（自举一致） | ●（Document/命令流/BRP，默认同进程） | ◐（L3 demo，自带渲染器） |
| 编辑器交付 | ● | ● | ● | — | ○ |
| 脚本表达力 | ●（C++/BP/Verse） | ●（C#） | ◐（GDScript） | ◐（RCC 新语义，未证） | ○（0 消费者） |
| 动画 | ● | ● | ◐ | ○（设计有，代码无） | ○（L0） |
| 物理 | ●（Chaos） | ●（PhysX/Havok） | ◐（Jolt） | ◐（XPBD 设计） | ◐（CPU L2/L3，不 step） |
| 音频 | ●（MetaSounds/Wwise） | ●（FMOD/Wwise） | ◐ | ◐（DSP 厚） | ○（集成 L0） |
| 大世界 | ●（World Partition） | ◐（Addressables） | ○ | ●（设计完整） | ○（0 Plugin） |
| 网络 | ●（Iris） | ◐（NGO） | ○ | ◐（设计完整） | ○（无 tick） |
| 主机/平台 | ● | ● | ◐ | ○（无后端） | ○ |
| 生态/内容 | ● | ● | ◐ | ○ | ○ |
| 工程可验证性 | ●（内部） | ●（内部） | ◐ | ●（47,661 测试/219 文档/门禁） | ◐（测试海量但硬件静默 skip、92 红） |

**读法**：Prism 的「设计」列有 7 个 ●，三家里只有 Godot 在「世界模型一致性/编辑器架构」上有 ●；但 Prism 的「交付」列有 8 个 ◐、0 个 ●。这就是「范式差成立、产品差不成立」的量化表达。

---

## 13. 范式判定：四条真范式、四条强化、四条跟随、四条话术

这是本文最重要的表。判断标准：**是否改变了「什么是真相/身份/执行单位/编辑期与运行期的关系」**。只改变实现质量、不改变这些定义的，一律不算范式。

需要先说明一处口径差：C-content 的独立取证把「真范式差异」收缩到**两处**（编辑器接口层、物理全物态内核），本文列了**四条**（身份分层、派生数据契约、编辑真相分离、RCC）。差异来自标准宽严：

- **最严标准（是否改变运行语义）**：只有 RCC（执行从命令序列变成依赖图）够格；统一 XPBD 内核在语义上也够格，但因运行验证为零，本文把它放在「强化/跟随」。身份分层与派生契约是「架构/治理」层的构成性差异，不改变单帧运行语义。
- **本文采用的标准（是否改变真相/身份/契约的定义）**：四条都成立，因为它们分别改了「身份是什么」「派生数据归谁管」「编辑器持有什么」「程序如何执行」。

两种说法不矛盾，但读者应知道：**说「Prism 有四条真范式」时，其中三条是架构/治理层（身份、派生契约、编辑真相分离），只有 RCC 是运行语义层；物理统一内核在运行语义上够格，但未验证，未计入。**

### 13.1 四条真范式（改变了定义）

| # | 主张 | 与谁比 | 为什么是范式 | 证据 | 风险 |
|---|---|---|---|---|---|
| 1 | **身份分层**：Entity/LocalEntityId/StableGuid/PersistentId/StableTypeId/AssetId/StableId | UE 的 UObject 指针、Unity 的 GUID、Godot 的 NodePath | 三家都是「一种身份打天下」；Prism 把仿真/作者/类型/内容/程序身份拆开，每类用最适合的结构 | `docs/prism_scene_design_zh.md:232-258`、`pkg/prism_reflect/src/registry.rs:119`、`docs/prism_rcc_design_v2_zh.md` StableId 定义 | 跨层映射复杂度；映射表可能比对象图更重 |
| 2 | **派生数据契约 + 单一 Bake Kernel + 确定性等级** | UE DDC（内部实现）、Unity ArtifactDB、Godot `.import` | 三家把派生数据当私事；Prism 把它变成有登记表、有确定性等级、有「禁止第二实现」硬约束的治理对象 | `docs/prism_derived_data_contract_zh.md:11-118` | 工具链负担；每个 importer 都要登记，否则契约失效 |
| 3 | **编辑真相分离**：Document + 命令流 + 响应式视图 + BRP 观测协议 | UE/Unity 进程内单体、Godot 自举单体 | 三家编辑器都持有世界；Prism 让编辑器只持有 Document，运行时世界只被观测/命令提交；进程内/跨进程只是部署选项 | `docs/prism_editor_framework_design_zh.md:62-110` | 协议延迟/冲突/调试体验；远程比进程内难一个量级 |
| 4 | **RCC 因果程序**：Cell/Effect/State/Trigger/Constraint + 按需拉取 + 偏序 + epoch | Blueprint exec 线、C#/GDScript 语句、Verse | 三家都是命令序列 + 程序计数器；RCC 换成依赖图 + 按需求值 + 稳定线性化 | `docs/prism_rcc_design_v2_zh.md:1-200` | 作者认知/调试/性能/生态，四重未证 |

### 13.2 四条强化（同范式，做得更严格）

| # | 主张 | 与谁比 | 为什么不是新范式 | 价值 |
|---|---|---|---|---|
| 5 | **ECS 作为唯一真相** | Unity DOTS（旁路）、UE Mass（旁路）、Bevy（主世界但无 AAA 层） | ECS 主世界已有先例；Prism 的增量是把流送/回滚/GPU/反应式塞进同一个 ECS | 消除「两套世界」，让 prefab/level/streaming/复制共用一套机制 |
| 6 | **Scene 作为编译单元**（作者态对象图 → 运行态列存计划） | Godot 的 scene 树、Unity 的 prefab | 「作者态模板 + 运行态实例化」是既有范式；Prism 的增量是列块 memcpy/COW/mmap + 属性级 override + 常驻档位 | 同时拿 Godot 的易用与 DOTS 的性能，三家没做到的组合 |
| 7 | **声明式帧图 + 构图事务性 + Fabric 声明层** | UE RDG、Unity SRP RenderGraph、Frostbite FrameGraph | 声明式帧图是既有范式；Prism 的增量是「构图失败不消耗 PassId、已有依赖不丢」以及把语义选择（FeatureCatalog）与排序切开；所谓 codegen 仍是 `&'static` 手工常量，不能算范式 | 把「构图失败」从事后调试变成可恢复事务，并把「选哪些 pass」变成可解释的声明 |
| 8 | **固定步 + 子应用流水线 + 可换 Runner** | UE Tick Group、Unity PlayerLoop、Fix-Your-Timestep | 每个机制都有先例；Prism 的组合更干净 | 确定性心跳 + 仿真/渲染重叠 + headless server 一套壳 |

**补记三条没进主表、但值得单列的内核级强化**（它们不改变「四条真范式」的计数，因为要么是既有范式的范围扩展，要么是工程契约）：

- **通用决策运行时**（§5.4）：状态图/SCXML 是成熟范式，Prism 的创新是「AI/玩法/动画/UI 共用一份不可变 Plan + Cursor/Batch 双运行时 + 纳入确定性契约」。比 UE 的 AI 专用 StateTree、Unity 的动画专用 Animator、Godot 的无内建状态机，范围更宽。
- **Fiber 作业图**：Chase-Lev 本地队列 + 依赖 Counter + 「等待不阻塞 worker」，并成为 ECS 调度与 App 子应用流水线的共同执行底座。UE TaskGraph 的任务不可挂起，Unity Job System 的 Safety 在托管侧；Prism 把 fiber 做进内核，是「多核近线性」宣称的根据，但也是平台相关 unsafe 的高风险点。
- **可观测性作为内核契约**：`Event/Span/Counter/Marker` 五元组 + 线程本地环形缓冲 + release 可编译期归零，而不是外挂 profiler。UE Insights/Unity Profiler/Godot Monitor 都是外挂或半外挂；Prism 把它做成 L3 层，但埋点开销与跨线程时间戳对齐仍是自承风险。

### 13.3 四条跟随（重写，不是创新）

| # | 域 | 跟随谁 | 说明 |
|---|---|---|---|
| 9 | 物理 | Chaos/PhysX/Jolt/XPBD 文献 | XPBD + 多求解器 + 全物态耦合是设计亮点，但内核范式是既有文献 |
| 10 | 音频 | Wwise/FMOD/MetaSounds | DSP 实现厚，但 3D/HRTF/遮挡/编码都在追赶 |
| 11 | 世界流送 | UE World Partition | cell/HLOD/OFPA/数据层都是 UE 形态；Prism 的增量是「世界是 scene 的空间组织层」 |
| 12 | UI | Slate/UMG、UI Toolkit、Godot Control | Loom 是自研必要，但范式是保留模式 + 声明式 |

### 13.4 四条话术/未证（必须被戳破）

| # | 话术 | 现实 | 应该怎么说 |
|---|---|---|---|
| 13 | 「成本 ∝ 变化量」 | dirty query 未证严格 `O(change)`；文档 §22 自己承认高基数/并发/回填仍未验收 | 「目标是最低成本，已有工作计数门禁，但未证明严格 O(change)」 |
| 14 | 「AAA 级」 | 仓库自己的 DoD 2/10，AAA 面 0%，无可玩 demo | 「AAA 是设计目标与验收清单，不是当前状态」 |
| 15 | 「WASM 支持已存在」 | `impl WasmHost` 在 `#[cfg(test)]`，`WasmScriptBackend` 只在测试构造，0 生产接入 | 「WASM 有库内原型，宿主是伪的，未接生产」 |
| 16 | 「141 万行渲染」 | 0 生产帧，唯一装配新 RHI 的可执行是 `tools/render_triangle`，实际出图仍是 Bevy/wgpu | 「渲染是最大的代码资产，也是最大的未接线孤岛」 |

**判定小结：**

- **真范式 4 条**：2 条架构/治理层（身份、派生契约）已落到库级/CLI 级；编辑真相分离与 RCC 只有 demo/原型。
- **强化 4 条**，其中 1 条（Scene）设计最成熟，1 条（帧图）实现最深，2 条（ECS/App）是底座。
- **跟随 4 条**，都是「必须重写一遍」的域，不构成对三家的超越。
- **话术 4 条**，是内部文档最容易自我欺骗的地方，也是本文要明确拒绝的地方。

---

## 14. 为什么三家没有这么做：路径依赖，不是愚蠢

如果 Prism 的四条真范式真的更好，为什么 UE/Unity/Godot 不做？

### 14.1 对象图是「一个模型解决五个问题」的最优解

编辑器选择、撤销、序列化、脚本、GC、资产引用——这六件事在对象图上都是「免费」的。拆成多层身份后，每一件都要重新实现：

- 编辑器选择要 `Entity → PersistentId` 反查。
- 撤销要命令化，不能直接改对象。
- 序列化要 schema + 稳定字段 ID，不能靠反射。
- 脚本要 `Entity` 句柄 + reflect 路径，不能 `GetComponent<T>()`。
- 生命周期要显式 despawn + 代际索引，不能 GC。
- 资产引用要 `AssetId` 映射，不能 `TSoftObjectPtr<UStaticMesh>`。

Prism 愿意付这个成本，是因为它是 greenfield，没有历史包袱；UE/Unity 不愿意，是因为他们有 10^5 个已发行项目、百万级插件/资产、二十年的人才与教材。**这不是架构优劣，是迁移成本。**

### 14.2 三家的「旁路」其实是很聪明的妥协

UE 没有把整个世界改成 ECS，而是让 MassEntity 处理海量轻实体、Niagara 处理粒子、Nanite 处理几何、Lumen 处理 GI——每个子系统在自己的数据模型里最优，通过边界与对象图交互。Unity 让 DOTS 做另一套世界，Godot 让 server 层做派生数据。这些都是「不拆主世界，只拆热点」的工程智慧。

Prism 的选择是「拆主世界」，收益是全局一致性，代价是**所有东西都要自己重建**。这两种策略没有绝对优劣，取决于团队规模、时间、生态。**Prism 的赌注是：用 Rust + 契约 + 自动化，能把重建工具链的成本压到比三家迁移对象图的成本更低。这个赌注还没有被证明。**

### 14.3 编辑器是最难拆的一层

UE/Unity 的编辑器之所以进程内，是因为「低延迟 + 强一致 + 可撤销」三件事在进程内最容易。Prism 的远程编辑器要同时解决命令协议、增量同步、运行时观测、大世界流送，任何一件做不好都会比进程内更难用。这不是「他们没想到」，是「他们算过账」。

**所以，Prism 的范式优势不是「更聪明」，而是「没有包袱」。** 没有包袱是优势，也是诅咒：你可以设计得最干净，但你必须从零证明它能用。

---

## 15. Prism 必须证明的四个命题

如果这四个命题不能在可接受的时间内被证伪/证实，上面所有范式讨论都只是神学。

### P1 可运行：一帧闭环

**判据（可执行）：**

```bash
cargo test -p prism_runtime                      # 绿
cargo run -p prism_runtime                       # submitted=1 failed=0
cargo test -p prism_render_app --lib             # 0 failed
PRISM_REQUIRE_GPU=1 cargo test -p prism_render_app --lib   # 绿
```

**当前**：`submitted=0 failed=1`，`panic main.rs:16`；`render_app` 738 passed / 92 failed；`PRISM_REQUIRE_GPU` 在 CI 里从不设置。

**意义**：没有这一帧，所有「渲染设计」都是纸面；有了这一帧，才能谈画质。

### P2 内容闭环：一个场景从资产到画面

**判据：**

- `.prism` 场景 → `asset_build_cli` → `.ucas` → 运行时加载 → ECS → 渲染出帧。
- 编辑器消费资产容器（当前 0 引用）。
- 10^5 实体 + GB 级资产 + 公里级世界下，编辑器交互延迟有界（D8）。

**当前**：资产 CLI 是唯一 L4，但运行时只走到 `load_scene_template`；编辑器不消费容器；世界系统 0 Plugin。

**意义**：没有内容闭环，Prism 只是一个「能跑测试的引擎」，不是一个「能做游戏的引擎」。

### P3 范式收益可测：四条真范式各有一个数字

| 范式 | 可测指标 | 当前 |
|---|---|---|
| 身份分层 | 复制 prefab / 移动资产 / 改节点名后，引用断裂率 = 0；映射开销 < X μs | 无数据 |
| 派生契约 | 所有 `OfflineShipped` 双跑逐字节一致率 = 100%；增量重建时间 vs 全量 | CLI 有双跑，未全量 |
| 编辑真相分离 | 同进程/远程两种模式的命令回放 100% 一致；远程字段编辑延迟 p99 < 16ms；结构编辑 barrier 不丢命令 | 无数据（远程只支持字段级） |
| RCC | 同语义程序在 T0/T1/T4 输出一致；热更新不丢帧；vs Blueprint 的开发效率 | 0 生产消费者 |

**意义**：范式如果不能用数字证明收益，就只是审美。

### P4 产品切片：5 分钟垂直切片

**判据**：一个角色在场景里跑动、有动画、有声音、有物理碰撞、有一个技能（RCC 或 Rust）、有一个 UI、能暂停/恢复、能存档/读档。**不要求 3A 画质，要求全链路。**

**当前**：动画 L0、音频集成 L0、物理不 step、脚本 0 消费者、渲染 0 帧。**这个切片目前做不出来。**

**意义**：这是唯一能检验「四层真相拆分是否真的更好用」的实验。没有它，所有设计争论都是口头的。

---

## 16. 对三类读者的结论

### 16.1 技术决策者

- **不要现在迁移。** Prism 不是「更快的 UE」，是一台**宪法不同、尚未下水**的引擎。它的设计值得研究，但不具备生产可用性。
- **如果你的团队是 greenfield、有 5 年以上窗口、且愿意自建工具链**，Prism 的四条真范式是四台里最自洽的起点；尤其是身份分层、派生契约、编辑真相分离，能省掉对象图引擎的长期结构性债务。
- **如果你要的是两年内出货**，UE/Unity 仍是唯一选择；Godot 适合小团队/开源/可控性优先的项目。

### 16.2 投资人/战略

- Prism 现在的资产是**设计宪法 + 契约 + 47,661 个测试 + 219 篇文档**，不是产品。它的价值在于「如果四条真范式被验证，它提供了一条绕过 UE/Unity 对象图债务的路径」。
- 最大的风险不是技术，是**产品化工作量**：动画、音频集成、主机后端、DCC 导入、编辑器产品化、生态，每一项都是数年。
- 最该看的里程碑不是「代码行数/测试数」，而是 P1/P2/P4 三个闭环。**在 P4 之前，不要用「次世代」定价。**

### 16.3 工程师

- **可以直接借的四条**：身份分层（Entity/PersistentId/AssetId/StableId）、派生数据五元组 + 单一 Bake Kernel、编辑器命令流 + 协议、RCC 的 DepLog/memo/epoch 语义。这四条不依赖 Prism 整体，可以移植到任何引擎/工具链。
- **不要借的四条**：47,661 个测试不等于可运行；219 篇文档不等于产品；「成本 ∝ 变化量」不等于已证明；「141 万行渲染」不等于能出帧。**证据阶梯比代码规模重要。**
- 最值得读的三份文档：`docs/prism_engine_completion_status_20261102_zh.md`（诚实审计）、`docs/prism_derived_data_contract_zh.md`（治理范式）、`docs/prism_rcc_design_v2_zh.md`（执行语义）。

---

## 附录 A：关键证据表

| 论点 | 证据 |
|---|---|
| DoD 2/10、渲染主链 0 帧 | `docs/prism_engine_completion_status_20261102_zh.md:14-40` |
| 规模 2,757,633 行 / 47,661 测试 / 219 文档 | 同上 `:82-105` |
| 二进制可达 80/168 crate | 同上 `:107-118` |
| runtime 失败链 | 同上 `:124-149`；`pkg/prism_runtime/src/main.rs:16`、`lib.rs:199-203` |
| 编辑器绕过引擎渲染 | 同上 `:151-161`；`pkg/prism_editor_app/src/desktop_scene.rs`（2,894 行） |
| 92 红 / WGSL 断点 | 同上 `:175-183`；`pkg/prism_render_app/src/lighting_gpu.rs:459` |
| 光照 5/16、无 shadow、GI 拒绝 | 同上 `:209-216`；`recipe_backend.rs:239-265`、`lighting.rs:919-941` |
| 物理/音频/动画/世界/脚本缺口 | 同上 `:218-258` |
| 渲染差距十条 | `docs/prism_render_vs_ue5_gap_zh.md:0.2` |
| 渲染消费者 0 / 唯一 RHI 可执行 | 同上 §2/附录 A |
| 派生数据五元组 | `docs/prism_derived_data_contract_zh.md:11-38` |
| 禁止第二实现 | 同上 `:107` |
| 身份分层 | `docs/prism_scene_design_zh.md:228-268`；`docs/prism_rcc_design_v2_zh.md` StableId |
| Scene 三层 + 列存 | `docs/prism_scene_design_zh.md:170-240`、`:343-408` |
| 编辑器 D1–D10 | `docs/prism_editor_framework_design_zh.md:62-110` |
| 帧图五段编译 + 构图事务 | `docs/prism_render_graph_design_zh.md:49-155`、`:194-333`；`pkg/prism_render_graph/src/codegen.rs:235,283,435-495` |
| RCC 五实体/不变量 | `docs/prism_rcc_design_v2_zh.md:1-120` |
| ECS 三支柱 + 诚实边界 | `docs/prism_ecs_design_zh.md:73-140`、`:579-608` |
| App 插件/调度/定步 | `docs/prism_app_design_zh.md:53-100`、`:143-200` |
| 资产一包一身份 | `docs/prism_asset_design_zh.md:1109-1200` |
| 资产管线 L4 | `docs/prism_engine_completion_status_20261102_zh.md:260-263` |

## 附录 B：方法与局限

- **只读**：本文除本文件外未改动仓库；未跑全量 `cargo build/test`（工作树 1,131 条未提交，任何全量结果都不可归因）。
- **Prism 数字**：来自仓库自己的审计/差距文档（基线 2026-10-21 至 2026-11-02）与本文作者的文档核对；未重新跑硬件测试。
- **外部引擎**：只依据公开架构文档/演讲/官方文档，不引用源码；版本以 **UE 5.8、Unity 6.6、Godot 4.7.2**（2026-11-09 核实）的公开能力为准。具体小版本会变化，本文比较的是构成性机制，不是版本特性；涉及版本增量的地方（Lumen Lite/MegaLights、Fast Enter Play Mode、HDR 输出）已单独标注。
- **评分**：§12 的 ●/◐/○ 是作者判断，不是可复现测量；它的作用是暴露「设计/交付」的落差，不是给引擎排名。
- **未覆盖**：主机认证细节、具体中间件集成、许可/商业模式、团队规模与路线图可行性；这些会影响产品成败，但不改变设计宪法。

## 附录 C：术语

| 术语 | 含义 |
|---|---|
| 真相（truth） | 引擎认为「权威」的数据；其他数据由它派生 |
| 身份（identity） | 跨时间/跨层稳定地指代一个东西的键 |
| 派生数据 | 由源数据 + 设置 + 内核版本计算出来的缓存/烘焙产物 |
| 帧图（frame graph） | 一帧内 pass 与资源的依赖图，编译成执行计划 |
| 偏序（partial order） | 只约束「谁必须在谁之前」，不约束全序 |
| epoch | RCC 的一次程序版本；热更新换 epoch，不打断在途调用 |
| BRP | Prism 编辑器的 JSON-RPC 协议（Bevy Remote Protocol 风格；进程内快路径 / 跨进程 / PIE） |
| L0–L4 | 设计/接口/库级/生产接线/真机验收五档证据 |

## 附录 D：还需要多少代码？（估算）

> 这不是承诺，也不是路线图。它只是把「还差多少」拆成可核对的量级，并明确口径：**净新增/必须重写的代码行，含测试**；不含「把现有 crate 接进 bin」的 diff（那部分单列「触碰存量」）。生产率按 800–1,500 行/人月（Rust、含测试/调试/评审/返工），研究性系统取低值。误差：T0 ±30%，T1 ±40%，T2/T3 ±50%。

### D.1 四档总量

| 目标 | 完成判据 | 净新增/重写 | 触碰存量 | 人月 | 日历（小团队） |
|---|---|---|---|---|---|
| **T0 第一帧** | `prism_runtime` 默认路径出 1 帧：相机、材质、阴影、一个前向 pass、present | **1–2 万** | 5–10 万 | 3–6 | 1–2 人 × 1–3 月 |
| **T1 五分钟切片** | 动画/音频/物理/脚本/编辑器 PIE/资产流送/样例场景全部进同一个帧循环 | **20–30 万** | 40–70 万 | 90–180 | 5–8 人 × 1.5–2.5 年 |
| **T2 可发行通用引擎** | Godot 4 级功能面（非 AAA 画质），PC 优先：材质/Shader 产品化、DCC 导入、编辑器产品化、cook/DDC、平台后端 | **100–160 万** | 150–250 万 | 1,000–1,800（80–150 人年） | 20–30 人 × 5–8 年 |
| **T3 UE5 同级** | Nanite/Lumen/VSM/Substrate/TSR/主机 RHI 与认证/全套工具链 | **300–600 万** | 300–600 万 | 3,000–6,000（250–500 人年） | 100+ 人 × 10 年+ |

### D.2 T0 / T1 拆解

**T0（1–2 万行）**：修 `lighting_gpu.rs:459` 的 `PrismMaterialHeader`（约 0.1–0.3K）；runtime 补相机/场景/可见性/材质快照（2–4K）；把 `WgpuInstance` 从零消费者的 `prism_render_scene` 提到驱动层（2–4K）；最小 shadow + forward + present pass 集（3–6K）；修 92 个红测试与 Gate A（2–4K）；胶水与测试（2–4K）。**这一档 95% 是接线和修错，不是新系统。**

**T1（20–30 万行）**：

| 缺口 | 净新增 | 说明 |
|---|---|---|
| 动画运行时 | 4–6 万 | 骨架/采样/混合树/状态机/root motion/事件/压缩/基础 IK；现有 `bevy_animation` 5.5K 是上游残件，不是 Prism 运行时 |
| 渲染产品路径 | 4–6 万 | PBR 材质、阴影、后处理、UI pass、资产绑定；不是 Nanite/Lumen |
| 脚本/RCC 最小闭环 | 3–5 万 | WASM 宿主 + RCC T0 SlotVM + journal/epoch；RCC 本体目前 0 代码 |
| 编辑器 PIE | 3–5 万 | 场景打开/编辑/播放/属性编辑；现有编辑器是自带迷你渲染器 |
| 资产运行时/流送 | 2–3 万 | 运行时 EDL、引用解析、流送；CLI 已有端到端 |
| 物理接入/角色 | 2–3 万 | `physics_ecs` 默认未启；补 step、角色控制器、碰撞事件 |
| 音频接入 | 1–2 万 | 33 个 crate 但 0 处 `add_plugins`；补 graph/mixer/3D/基础 HRTF |
| 样例/工具/打磨 | 2–3 万 | 5 分钟切片的内容、调试、性能基线 |

### D.3 T2 / T3 拆解

**T2（100–160 万行）**：渲染产品化 25–40 万；编辑器产品化（DCC 导入、材质编辑器、Prefab 工作流、Sequencer、构建面板、资产浏览器、撤销/协同、CJK）30–50 万；动画 8–15 万；物理 8–15 万；资产/cook/DDC 8–15 万；世界流送 5–10 万；网络 5–10 万；音频 3–6 万；平台/构建/CI 5–10 万；文档/样例/工具 5–10 万。

**T3（300–600 万行）**：虚拟几何 15–30 万；GI 15–30 万；VSM/光照 8–15 万；Substrate 10–20 万；TSR 5–10 万；PSO/Shader 编译 8–15 万；主机 RHI/认证 20–40 万；动画/IK/Sequencer 20–40 万；物理/破坏/布料/流体 20–40 万；音频 5–10 万；网络 10–20 万；编辑器/DCC 40–80 万；构建/cook/DDC/补丁 20–40 万；插件/生态 API 20–40 万。

### D.4 为什么不能「目标总行数 − 现有行数」

- 现有 2,757,633 行里，**976,956 行（35.5%）从未进任何 bin**；零生产消费者 63 个、779,078 行（28.3%）。有效基数只有 177 万行进 bin，真正生产可用的更少。
- 所以 T1 的 20–30 万净新增，对应 40–70 万存量触碰；T2 的 100–160 万，对应 150–250 万存量触碰。**Prism 的第一成本是「把已有代码接成闭环」，不是「再写新代码」。**
- 如果先做减法（砍掉体积雾/毛发/旧 `render_scene` 等孤岛，约 60 万行），T2 的净新增可少 30–50 万行；但会同时失去体积雾/毛发这类 AAA 卖点，这是产品选择，不是代码问题。
- 真正的成本大头不在渲染/核心，而在**内容管线、编辑器 UX、平台认证、文档/样例、性能调优、向后兼容**。UE5 是千万行级代码库，核心+渲染可能只有几百万行，其余是工具、平台、内容管线和遗留；所以 T3 的 300–600 万是「能力面」估算，不是 codebase 总量对齐——即便补到 900 万行，Prism 的工具链深度仍不如 UE。

### D.5 如果只想证明范式

| 范围 | 净新增 | 人月 |
|---|---|---|
| RCC T0（Cell/Effect/Trigger/Constraint + journal + epoch） | 2–3 万 | 6–12 |
| 身份分层 + 派生契约的可复现 benchmark | 1–1.5 万 | 3–6 |
| 一个用 RCC 驱动的垂直 demo | 1–1.5 万 | 3–6 |
| **合计** | **4–6 万** | **12–24** |

这比「做引擎」便宜一个数量级，也是本文认为最该先做的事：**先用 4–6 万行证明「范式能跑」，再决定要不要为它补 100 万行产品化。**

### D.6 一句话

**第一帧 1–2 万行；五分钟切片 20–30 万；可发行的通用引擎 100–160 万；UE5 同级 300–600 万。** 但这些数字只在「闭哪个环」确定后才有意义：不闭 P1（一帧）/P2（内容）/P4（垂直切片），写多少行都只是把零消费者从 63 个变成更多。

## 附录 E：功能设计缺口（相对 UE/Unity/Godot 的产品面）

> 这一节只问「设计」：有没有一份能指导实现到验收的架构/契约/工作流文档。不问「代码写没写」——代码缺口见附录 D。

### E.1 先看文档分布

219 篇文档里，效果层占绝对多数：GI/光照 18 篇、渲染 31 篇、world 49 篇、editor 47 篇；动画 1 篇、网络 1 篇；**导航/寻路、DCC 导入、视频播放的独立设计文档为 0 篇**（按文件名统计）。这不是说效果层不该深挖，而是说设计带宽严重偏向「内核」，**生产链几乎空白**。

### E.2 P0：缺了就不是「能做一个游戏」的引擎

| 功能 | 现有设计 | 缺的设计 | 为什么 P0 |
|---|---|---|---|
| **DCC 导入与内容转换** | `asset_build` 有通用 importer 协议 + PNG 垂直切片；FBX/glTF/USD 只出现在架构图 | 格式解析、子资产、材质/骨骼/动画映射、单位/坐标/朝向、重导入策略 | 美术内容进不来，后面全是空转 |
| **动画运行时** | `animation_engine_design` 515 行，代码 0 | 动画图编辑器、面部/口型、压缩/流式、与 DCC 的重定向管线 | 角色动不了，就没有「游戏」 |
| **Gameplay 框架** | `gameplay_design` 1115 行，代码 0 | Lyra 级模板、GAS/Tag/Input 的编辑器工作流、网络权威边界 | 没有它，只能写 Demo，做不出玩法 |
| **导航/寻路/群体** | 只有 `gameplay_design` §29 一段 | navmesh 生成/流式、动态障碍、避障、群体/编队 | AI 不会走路，关卡做不大 |
| **打包/发行** | `asset_build` 的 Cook 内核 + CLI `package/validate` | 游戏级 packaging、SKU/平台变体、补丁、启动器、商店、崩溃上报 | 做得出来，发不出去 |
| **编辑器核心工作流** | 编辑器框架 + graph/timeline/sequence 面板 | 地形 sculpt/paint、植被绘制、材质图、动画图、构建/发行面板 | 只有作者自己能用，别人用不了 |
| **渲染产品化** | 帧图/材质 ABI/GI/VSM/虚拟几何都有设计 | Shader 编译/变体/PSO 预缓存、材质 authoring/预览、pass 库验收 | 「能出图」和「不卡顿地出图」是两件事 |

### E.3 P1：缺了就不是「通用引擎」

| 功能 | 现有设计 | 缺的设计 |
|---|---|---|
| **统一环境系统** | 大气/天气/云散落在 `aaa_advanced_features`、`volumetric`、`gi_lumen` | 天空/大气/云/天气/时间/风/曝光的统一模型与编辑工作流 |
| **破坏/断裂** | `physics` §28 布料撕裂 + `gameplay` §46 一段 | 刚体预断裂、几何集合、碎块生命周期、网络同步、破坏编辑器 |
| **载具动力学** | `gameplay` §30 玩法设计 | 轮胎/悬挂/传动/物理耦合/网络同步的载具求解器设计 |
| **本地化/无障碍** | UI `i18n`/`a11y` crate + `audio` §35 | 资产抽取、翻译记忆、配音/字幕、认证级无障碍规范 |
| **视频/媒体** | 无 | 视频播放、媒体纹理、字幕、流式与平台解码 |
| **主机/移动/XR** | `platform_design` 的差异矩阵 | 各平台后端、认证、性能档、输入/商店/生命周期 |
| **在线服务** | `network_design` 的复制/预测/AOI/服务器网格 | 大厅、匹配、排行、云存档、账号、跨平台、运营后台 |
| **光照/导航烘焙** | 运行时 GI / 运行时导航 | lightmap/静态光照、navmesh bake、增量烘焙与 DDC 接线 |
| **性能工具** | diagnostic + editor profiler 切片 | 帧调试器、GPU capture、内存/资源热图、自动性能门禁 |

### E.4 P2：生态与长尾

- **插件/模组/市场**：目前只有 `app` §14.7 的 mods 一段；缺签名、版本兼容、沙箱、分发、市场审核。
- **AI 感知/行为/群体**：StateTree 只解决「决策」，缺感知、黑板、群体、导航的整合设计。
- **程序化生成编辑器**：地形设计有 PCG 运行时，缺节点图、预览、烘焙、植被散布的编辑工作流。
- **文档/样例/教学**：没有「从零做一个游戏」的样例工程与教程，这是生态的入场券。

### E.5 如果只补三个设计

1. **内容入口**：DCC 导入 + 纹理/网格/动画烘焙 + 打包发行。这是「内容进得来、产品出得去」的一条线。
2. **玩法主链**：Gameplay + 动画 + 导航。这是「能做出一个游戏」的最小闭环。
3. **编辑器工作流**：地形/植被、材质图、动画图、构建面板。这是「别人也能做游戏」的前提。

这三条补完，Prism 才从「内核集合」变成「引擎」；再补环境/破坏/载具/在线，才是「AAA 通用引擎」。

### E.6 结论

**Prism 缺的不是功能，是「功能之间的生产线」。** 效果层的设计已经够多，下一批设计应该写给「内容如何进来、如何被编辑、如何变成玩法、如何发出去」——而不是第 22 版 GI。

### E.7 附：如果做环境系统，边界应该怎么切

- **它拥有**：`EnvironmentState`（time_of_day/day/weather/blend/wind/wetness/snow/cloud/fog/exposure）、`WeatherProfile`/`WeatherTimeline`、固定步状态机与过渡、每帧不可变 `EnvironmentFrame`、网络/回放用的压缩状态。
- **它不拥有**：天空/云/雾的 shader 与 pass（render）、雨声/雷声混音（audio）、风对布料/植被的力（physics/vegetation）、雨雪粒子（VFX）、曝光后处理（render）。
- **渲染侧仍是一等公民**：Sky/Cloud/Fog/Atmosphere 必须是帧图里的正式 pass，有显式输入/输出/验收，不能塞进后处理 hack；但它们的输入来自 `EnvironmentFrame`，不拥有 time/weather。
- **写入只走命令**：`SetTimeOfDay`、`SetWeather`、`PushProfile`、`BlendTo`；消费者只读 frame，不允许自己保存一份 time/weather。
- **crate 切法**：`prism_environment`（core，无 render 依赖）、`prism_environment_render`（天空/云/雾绑定）、`prism_environment_authoring`（profile/timeline 编辑器）。
- **验收判据**：网络/回放只靠 `EnvironmentState` 能复现同一天气；render/audio/physics/vegetation 都不再各自维护 time/weather；删掉环境系统时这些消费者编译失败，而不是静默用默认值。

> **2026-12-31 落地**：以上仍是**假设边界**，其可执行契约已单独成文于 [prism_environment_engine_design_zh.md](prism_environment_engine_design_zh.md)：两层权威（`ClimateTruth` / `WeatherTruth`）、命令事务语义与冲突裁决、`EnvironmentFrame` 逐字段 ABI、T0–T3 预算与 L0–L4 降级、五类扩展点。本节"删掉环境系统时消费者编译失败"由该文档 §13.3 的 trybuild 门禁落实；"只靠 `EnvironmentState` 复现天气"由 §5 的黄金回放落实。E.7 的判词保留为历史决策，不再作为实现依据。

## 附录 F：案例拆解——Cozy: Stylized Weather 3

> 样本：`/Users/wangkailong/Documents/GitHub/Weather`（Distant Lands，Unity Asset Store 商业资产，Unity Asset Store EULA 授权，**不可直接移植代码**）。选它是因为它正好是「天气归渲染」的成熟形态：产品完成度高，架构反例典型。

### F.1 规模与形态

| 项 | 数值 |
|---|---|
| UPM 包 | 8 个：core / blocks / eclipse / habits / horizon / link / plume / resound |
| 版本 | core 3.6.2，其余 1.0–1.9；Unity 2021.3 / 2022.3 |
| C# | 30,207 行（Runtime 18,149 / Editor 12,002） |
| Shader | 31 个 `.shader/.hlsl/.compute`，以 URP 为主（`UniversalPipeline` 标签） |
| 测试 | 仓库内 0 个测试文件 / 0 个测试 asmdef |
| 最大文件 | `CozyWeather.cs` 1,294 行；`CozyWeatherEditor.cs` 1,070 行 |
| 全局 shader 写 | 171 处 `Shader.SetGlobal*` |
| 模块 | ~30 个 `CozyModule`（time/weather/atmosphere/climate/wind/ambience/event/save/satellite/…） |

### F.2 一张图看清数据流

```
CozyWeather : MonoBehaviour  (1,294 行, 245 个 public 成员, 100+ 序列化字段)
  Update()
    ├─ RaiseOnFrameReset
    ├─ RaiseUpdateWeatherWeights   ← CozyWeatherModule / ecosystem
    ├─ RaiseUpdateFXWeights        ← 各 FXProfile
    ├─ RaisePropogateVariables     ← 各模块把字段 copy 回 weatherSphere
    └─ RaiseCozyUpdateLoop         ← time/climate/wind/interactions/...
  LateUpdate()
    ├─ 天球跟随相机（Camera.main）
    └─ UpdateShaderVariables()
         └─ 171 处 Shader.SetGlobal* + RenderSettings.ambient*
  子物体
    ├─ Skydome / Cloud dome / Fog dome（dome mesh + URP shader）
    ├─ Sun Light（直接改 Light + RenderSettings.sun）
    └─ Particle FX / Audio FX
```

关键：**没有 `EnvironmentState`，没有 `EnvironmentFrame`，没有 pass 契约**。`weatherSphere` 的字段就是"真相"，`LateUpdate` 把字段写进全局 shader；所有模块每帧把值 copy 进这个 god object。

### F.3 做得好的六件事

1. **美术导向的 `VariableProperty`**：每个变量可选 constant 或 gradient/curve，按一天 0..1 求值（`Runtime/Utility/CustomProperty.cs`）。这是"作者调天气"的正确抽象，比一堆 float 滑条强得多。
2. **天气 = FX 组合**：`WeatherProfile` 持有 `FXProfile[]`，包括 Cloud / Filter / Precipitation / Audio / Thunder / Wind / Climate / Particle / Visual / Event / Multi。每个 FX 按权重 `PlayEffect(weight)`，天气 profile 就是"效果配方"。
3. **Ecosystem / forecast**：5 种选择模式（manual/forecast/dailyForecast/automatic/random），加权随机、min/max 时长、`forecastNext` 约束、biome 权重合并（`CozyEcosystem.cs:171-208`）。这比"随机换天气"高一个产品级。
4. **Biome 体积**：`CozyBiome` 用 Collider + distance/time 权重，每个 biome 可带独立的 atmosphere/climate/ambience/weather 模块（`CozyBiome.cs`）。这是"环境区域"的雏形，和 Prism 的 World Partition / scene 分层可以对接。
5. **模块化打包**：core + 可选模块，UPM 依赖清晰；对商业资产这是正确的产品结构。
6. **编辑器体验**：12,002 行编辑器代码，setup wizard、custom inspector、profile editor、scene tools；这是它能卖钱的核心，不是 runtime。

### F.4 八条硬伤

1. **God object**：`CozyWeather` 1,294 行、245 个 public 成员、100+ 字段；每个模块都往它身上 copy。加一个环境量要改 god object + 所有模块 + shader ID。
2. **真相归渲染/场景**：time/weather/climate 都是 MonoBehaviour 字段，headless server、回放、离线 cook 拿不到权威状态。
3. **帧率相关、无确定性**：`Time.deltaTime` 遍布 time/climate/weather transition；过渡用协程；forecast 用 `UnityEngine.Random`，无种子、无固定步（`CozyTimeModule.cs:204-214`、`CozyUtilities.cs:36-56`）。
4. **171 处全局 shader 状态**：`Shader.SetGlobal*` 是进程级，多相机/分屏/VR 直接互相污染；没有 per-view 参数，也没有 pass 级输入输出。
5. **Save/Load 不可靠**：`CozySaveLoadModule` 存在，但 `Load(int slot)` 永远读 `CZY_Save_0`；`LoadFromExternalJSON(JSONSave)` 实际用 `PlayerPrefs` 覆盖本地 `save`，忽略入参；climate（snow/wetness）、wind、biome 权重都没存（`CozySaveLoadModule.cs:110-141`）。
6. **联机只是状态广播**：`LinkModule` 每 0.5s 发一次 time/day/year + profile 索引 + 权重，客户端整体替换；无插值/预测/权威模拟（`LinkModule.cs:100-140`）。更糟的是 time 以 0..1 百分比发送，而 `timeSettingSensitivity` 默认 2，跨端时间同步条件基本恒不成立。
7. **"体积云"是粒子 chunk**：Plume 用 `Dictionary<Vector3Int, SetCloudPosition>`、每 chunk 一个 ParticleSystem、`framesBetweenRenders=10`；雾的 raymarch 只累积 shadow attenuation，`FogStyle.volumetric` 在 `UpdateShaderVariables` 里被注释掉（`PlumeModule.cs:64-79`、`CozyWeather.cs:726`）。
8. **零测试、Unity 锁死**：没有测试 asmdef；运行时依赖 `RenderSettings`、`Camera.main`、`ParticleSystem`、`Resources.Load`、`Shader.SetGlobal`，换引擎等于重写。

补充一个代码质量例子：`CozyWindModule.WindDirection` 的 setter 写成 `m_WindDirection = WindDirection;`，自递归（`CozyWindModule.cs:33-36`）；forecast 的过渡协程可被重复启动、互相覆盖权重。

### F.5 和 Prism「环境域」逐项对照

| 维度 | Cozy 的做法 | Prism 应有的做法 |
|---|---|---|
| 真相所有者 | `CozyWeather` MonoBehaviour（渲染对象） | `prism_environment` 仿真域，无 render 依赖 |
| 每帧产物 | 直接改全局 shader / RenderSettings | 不可变 `EnvironmentFrame`，消费者只读 |
| 时间推进 | `Time.deltaTime` + 协程 | 固定步 + 可序列化 `EnvironmentState` |
| 天气选择 | Ecosystem + 加权随机（无种子） | 确定性 scheduler + seed + 回放 |
| 区域 | `CozyBiome` 体积 + 权重 | 场景/World Partition 区域 + 环境混合体积 |
| 渲染 | dome mesh + 171 个全局 uniform | 正式 Sky/Cloud/Fog pass，输入 `EnvironmentFrame` |
| 音频 | `AudioFX` 播片段 | 环境参数驱动 mixer/occlusion，读同一 frame |
| 网络 | 0.5s 快照覆盖 | 压缩状态 + 插值/预测 + 服务器权威 |
| 存档 | PlayerPrefs + 不完整 DataSave | 版本化 `EnvironmentState` + 迁移 |
| 编辑 | ScriptableObject + 自定义 Inspector | authoring 资产 + timeline，不进入运行时真相 |

### F.6 该抄什么、不该抄什么

**该抄（作为 authoring/内容层）**：

- `VariableProperty` 的 constant/gradient/curve 三态；
- `WeatherProfile = FXProfile[]` 的配方式组合；
- Ecosystem 的 forecast/权重/min-max/forecastNext；
- Biome 体积 + 权重混合；
- 模块化打包与编辑器工作流。

**不该抄（作为 runtime 架构）**：

- god object 与字段 copy；
- 渲染器拥有 time/weather；
- 全局 shader 状态；
- `Time.deltaTime` + 协程过渡；
- 快照式联机；
- 粒子冒充体积云；
- 零测试。

### F.7 结论

**产品层 8/10，架构层 3/10。** Cozy 把"天气"做成了 renderer 的一组全局参数，所以它能卖资产、能快速出风格化画面；但它做不了服务器权威、回放、多消费者一致、多人同步——因为这些都要求"环境"先成为仿真真相。

它正好从反面证明附录 E.7 的边界：**天气可以是渲染的一等 feature，但不能是渲染的私有状态。** 对 Prism 来说，Cozy 是"环境 authoring 层"的好参考，不是"环境 runtime"的参考。

---

> **最后一句**：Prism 不是「更好的 UE」，也不是「更严格的 Unity」。它是四台引擎里唯一选择「拆开对象图」的。这个选择在宪法层面是先进的，在产品层面是昂贵的。它值不值得，不取决于文档写得多好，而取决于 P1/P2/P4 三个闭环能不能在还有人相信之前跑起来。
