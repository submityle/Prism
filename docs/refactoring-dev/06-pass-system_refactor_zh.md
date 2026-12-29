# 06 · Pass 系统深化设计：Semantic Pass、Pipeline Recipe 与 Frame Pass Instance

> **日期：2026-11-10。** 本文是 Pass 系统的目标设计、迁移方案和验收规范，不是实现完成声明。当前工作树包含大量并行未提交修改；文中“当前事实”只指本次审计可定位到的源码结构，所有性能目标均为待验证目标。

> **目标边界（当前权威）**：Pass 系统目标实现只走 Prism 原生 `prism_render_app`、Prism RHI、`prism_render_architecture::render_fabric` 与唯一的 `prism_render_graph/RenderGraph`。Bevy RenderApp、SceneRhi 和 legacy-bevy 不作为本设计的生产 Pass 权威或验收前提。

> 上层导航：[`00-overview_refactor_zh.md`](00-overview_refactor_zh.md)  
> 相关规范：[`03-shader-package_refactor_zh.md`](03-shader-package_refactor_zh.md)、[`04-frame-graph_refactor_zh.md`](04-frame-graph_refactor_zh.md)、[`05-render-fabric_refactor_zh.md`](05-render-fabric_refactor_zh.md)

## 0. 一句话

Pass 系统不再是一个承载所有职责的 `PassDescriptor` 表，而是四个正交层：

```text
Semantic Pass
  -> Selected Pass Binding
  -> Pipeline Recipe
  -> Frame Pass Instance
  -> Work Item / RenderGraph execution
```

其中：

- **Semantic Pass** 描述渲染特性的语义、资源契约、队列和依赖；
- **Selected Pass Binding** 描述设备、质量档和能力协商后的具体选择；
- **Pipeline Recipe** 描述 shader package、permutation、固定功能状态和绑定契约；
- **Frame Pass Instance** 描述当前帧、当前 view 中实际出现的 pass；
- **Work Item** 描述该 pass 具体处理哪些对象、cluster、像素工作或 dispatch 工作。

`PassKey` 是唯一的语义身份；`RenderGraph` 是唯一的资源依赖和 GPU 执行图；Queue 只负责工作项的生成、分箱和排序。

## 1. 参考产品与设计取舍

### 1.1 借鉴对象

| 参考 | 借鉴内容 | Prism 的取舍 |
|---|---|---|
| Frostbite FrameGraph | 虚拟资源、setup/execute 分离、生命周期和瞬态别名 | 作为资源图基础，不让它拥有材质语义 |
| UE5 RDG | Pass 参数/资源显式声明、pass flags、剔除、transient allocator、并行翻译 | 借鉴声明和编译边界，不复制宏和大一统参数结构 |
| Unity HDRP RenderGraph | typed pass builder、`PassData`、资源虚拟化、Native RenderPass 合并 | 借鉴 pass 数据和合并策略，不照搬 C# API |
| Granite | 资源状态追踪、barrier、queue ownership、后端级合并 | 只把后端同步放在 executor/compiler，不污染语义声明 |
| UE Substrate / Unity HDRP Material | Material、shader permutation、PSO 与 frame pass 分离 | 材质响应不等同于 GPU frame pass |

### 1.2 不借鉴的形态

以下方案明确禁止：

1. 再新增一个与 `RenderGraph` 并列的图编译器；
2. 用一个不断扩大的 `PassRole` enum 表示所有材质、阴影、后处理和域功能；
3. 让材质表、shader package 表和 frame graph 各自维护一套 pass identity；
4. 让 Queue 通过 `primary pipeline -> secondary pipeline` 之类的旁路关系推断 pass 拓扑；
5. 把每个材质 response、每个 shader permutation 都强行建成独立的 frame pass；
6. 为了性能默认启用 async compute、multi-queue 或 pass merge，而没有设备 profile 和 P50/P95/P99 证据。

## 2. 当前源码事实与问题边界

### 2.1 已有的正确地基

当前 Render Fabric 已经定义了 `PassTemplate`，包含 `PassKey`、资源访问、逻辑队列和显式依赖。[`types.rs`](../../pkg/prism_render_architecture/src/render_fabric/types.rs) 的 `PassTemplate` 是语义声明的正确位置。

当前 Fabric runtime 已能按稳定 `PassKey` 收集 recorder，并把编译后的访问 lowering 到已有 `RenderGraph`；这说明无需新建第三个执行图。[`runtime.rs`](../../pkg/prism_render_architecture/src/render_fabric/runtime.rs) 的 `RuntimePassBinding` 和 `prepare_runtime_with_object_imports` 是目标迁移的可复用入口。

当前 `prism_render_graph` 已负责 pass 节点、资源版本、拓扑、剔除、barrier、alias metadata 和执行录制。[`pass.rs`](../../pkg/prism_render_graph/src/pass.rs) 的 `PassNode` 已经是资源图执行层的核心类型。

### 2.2 当前需要收口的地方

当前 `pipeline_pass.rs` 仍是 driver-local pass set：

- `PassRole` 固定为 `Surface`、`ResponseLeft`、`ResponseRight`、`Composition`；
- `PassDescriptor` 没有保留语义 `PassKey`；
- `PassDescriptorTable::validate` 只接受单项或固定三项形状；
- `PassSet` 通过 `Vec<Vec<PassDescriptor>>` 表达，表索引与语义身份脱钩。[`pipeline_pass.rs`](../../pkg/prism_render_app/src/pipeline_pass.rs)

`FeaturePassBinding` 已经携带 `pass_key`，但 lowering 到 app-local `PassDescriptor` 时没有形成贯穿后续 queue、PSO 和 graph 的稳定 identity。[`feature_mapping.rs`](../../pkg/prism_render_app/src/feature_mapping.rs)

`SceneRegistry::pass_for_draw` 目前通过 execution family、module、permutation 和 phase 反向匹配 pass；这在多个语义 pass 共享 shader 或 phase 时会产生歧义。[`scene.rs`](../../pkg/prism_render_app/src/scene.rs)

Queue 通过主 pipeline 到 secondary pipeline 的 map 隐藏配对关系，`frame.rs` 再手工构造两个 raster pass 并重复声明资源读取。[`queue.rs`](../../pkg/prism_render_app/src/queue.rs)、[`frame.rs`](../../pkg/prism_render_app/src/frame.rs)

### 2.3 本文的判断

问题不是 `RenderGraph` 不能用，也不是需要再做一个更大的 pass enum。问题是：

```text
语义 pass identity
Pipeline/PSO identity
FrameGraph pass identity
Queue work identity
```

目前没有一条稳定、可验证、可追踪的 identity 链路。

## 3. 权威边界

Pass 系统必须维持以下四个权威，各管一件事：

| 权威 | 管什么 | 不管什么 |
|---|---|---|
| Material PCM | 材质扩展身份、能力和槽位 | frame pass、资源依赖、PSO cache |
| Feature Catalog / Render Fabric | 特性、变体、语义 pass 和服务契约 | 设备资源状态、真实 command buffer |
| Pipeline Library | shader package、permutation、PSO、绑定和 fallback | pass 拓扑、对象可见性、资源生命周期 |
| RenderGraph | 当前帧资源、依赖、剔除、屏障、别名、调度和录制 | 特性选择、材质表达、shader 语义 |

Queue / GPU Scene 是执行输入，不是第五个 Pass 权威：它生成 Work Item 并引用已选择的 pass instance。

## 4. 五种身份必须分离

### 4.1 `PassKey`：语义身份

`PassKey` 是静态、稳定、可序列化的语义身份，属于 Render Fabric。它不因：

- 设备变化；
- pipeline cache 重建；
- view 数量变化；
- 当前帧 resource id 变化；
- direct/bin 路径变化；

而改变。

`PassKey` 必须在 `FeaturePassBinding`、选定结果、Pipeline Recipe、Frame Pass Instance、diagnostics 和 capture 中保持可追踪。

### 4.2 `SelectedPassId`：选择结果身份

设备能力、质量档、可选服务和 fallback 解析后，一个语义 pass 可能绑定到不同实现：

```text
ShadowPageRender
  -> VirtualShadowMap implementation
  -> CachedAtlas implementation
  -> CascadedShadowMap fallback
```

选择结果必须记录：

- 原始 `PassKey`；
- 选择的 feature/variant；
- capability requirements；
- quality tier；
- fallback chain；
- selection digest；
- 被拒绝的替代项及原因。

选择只在设备初始化、质量切换或 graph topology 变化时发生，不能在每个 draw 中重新选择。

### 4.3 `PipelineRecipeId`：GPU 管线身份

Pipeline Recipe 只描述如何执行一个已选 pass：

```text
PipelineRecipe
  semantic_pass: PassKey
  execution_family: ExecutionFamily
  shader_package: ShaderPackageIdentity
  permutation: PermutationIndex
  fixed_function: PipelineState
  attachment_signature: AttachmentSignature
  bind_group_contract: BindGroupContract
  fallback_recipe: Option<PipelineRecipeId>
  recorder_kind: RecorderKind
```

它不包含当前帧的 texture id、buffer id、camera id 或对象列表。

### 4.4 `FramePassInstanceId`：当前帧实例身份

同一个语义 pass 可以在多个 view、camera、shadow atlas slice 或 reflection probe 中出现。实例 identity 至少包含：

```text
FramePassInstanceId
  semantic_pass: PassKey
  selected_binding: SelectedPassId
  view: ViewId
  domain_instance: DomainInstanceId
  frame_epoch: FrameEpoch
```

它绑定当前帧的逻辑资源，但不把物理 GPU id 作为语义身份。

### 4.5 `WorkItemId`：工作身份

Work Item 是 draw、dispatch、cluster、shadow page 或 ray candidate 的工作单元：

```text
WorkItem
  pass_instance: FramePassInstanceId
  geometry: GeometryHandle
  material: MaterialHandle
  instance_range: Range<u32>
  sort_key: u64
  indirect_range: Option<IndirectRange>
```

Work Item 可以在 CPU、GPU 或 CPU/GPU 混合路径生成，但不能改变 pass 的语义依赖。

## 5. 目标数据模型

### 5.1 `PassTemplate`：唯一语义声明

现有 `PassTemplate` 保留为语义声明的主入口，目标约束如下：

```text
PassTemplate
  key: PassKey
  queue: QueueClass
  accesses: ResourceUse[]
  depends_on: PassKey[]
  side_effect: SideEffectPolicy
  culling: CullingPolicy
  capability: CapabilityRequirement
  quality: QualityPolicy
  temporal: TemporalContract
  alternatives: AlternativeGroup[]
```

其中：

- `queue` 是 pass 唯一的逻辑队列来源；
- `ResourceUse` 是资源依赖和 barrier 的唯一输入；
- `depends_on` 只表达没有资源边也必须保留的语义控制边；
- `side_effect` 决定是否是 culling root；
- `capability` 和 `quality` 参与选型，不参与每帧 draw 分支；
- `temporal` 声明 history、frame lag、invalidating event 和首帧 fallback；
- `alternatives` 描述实现替代，不复制一份新的图编译器。

不建议将 shader module id、真实 bind group、物理 buffer id 放入 `PassTemplate`。

### 5.2 `PassBinding`：语义到执行的绑定

目标 `PassBinding` 是冻结的选择结果：

```text
PassBinding
  semantic: PassKey
  feature: FeatureId
  variant: VariantId
  package: ShaderPackageIdentity
  recipe: PipelineRecipeId
  recorder: RecorderId
  contract_digest: ArtifactDigest
```

它由 Render Fabric selection、shader package validation 和 Pipeline Library 共同生成，不能由 Queue 临时拼接。

### 5.3 `FramePassInstance`：资源和 work 的连接点

Frame Pass Instance 持有：

- `PassKey` 和 `PassBinding`；
- 已绑定的 `ResourceId` / typed graph handles；
- 当前 view、quality、history state；
- input/output attachment signature；
- work range 或 indirect buffer；
- recorder input snapshot；
- diagnostics span。

它是 Queue 和 RenderGraph 之间的唯一连接点。

### 5.4 `RenderPhase` 的边界

`RenderPhase` 只能是粗粒度排序桶：

```text
Opaque -> AlphaTest -> Transparent -> Overlay -> CustomOrder
```

它不表示：

- response program；
- pass semantic identity；
- shader execution family；
- resource dependency；
- frame graph queue。

## 6. Pipeline Recipe 设计

### 6.1 不再用固定 pass shape

当前单项或三项固定形状只适合早期 surface response。目标 pass set 应是任意数量的语义 pass：

```text
FeatureVariant
  -> [PassBinding]
```

合法性由以下约束决定，而不是由数组长度决定：

1. 每个 `PassKey` 至多绑定一次；
2. 每个声明的语义 pass 都有 binding；
3. 每个 binding 的 package identity 与 selected variant 相符；
4. pipeline attachment signature 与 `ResourceUse` 相符；
5. recorder 覆盖所有必需 pass；
6. alternative group 不能同时激活互斥实现；
7. capability、quality 和 temporal contract 必须闭合。

### 6.2 ExecutionFamily 不是 PassRole

`ExecutionFamily` 只描述 shader/执行组织，例如 fused、split、composition；它不承担 surface、shadow、outline 等业务语义。

业务语义由 `PassKey` 和 feature catalog 提供；执行形态由 `PipelineRecipe` 提供；资源写入由 `PassTemplate` 提供。

### 6.3 AttachmentSignature

Pipeline Recipe 需要声明固定功能输出的签名：

```text
AttachmentSignature
  colors: [format, sample_count, write_mask, blend_state]
  depth: Option<format, compare, write>
  viewport_policy
  raster_state
```

FrameGraph lowering 必须验证：

- recipe 的 color/depth attachment 数量与 pass resource contract 一致；
- format、sample count、load/store 行为相容；
- depth read/write 与 `AccessKind` 一致；
- secondary recipe 不得悄悄绑定不同的几何输入或 material ABI；
- pass merge 不得改变 attachment load/store 和 shader 可见结果。

### 6.4 Recorder contract

Recorder 不应重新决定资源依赖。它只能消费已验证的 `PassContext`：

```text
PassContext
  pass: PassKey
  resources: ResolvedPassResources
  work: WorkView
  pipeline: PipelineRecipe
  diagnostics: PassDiagnosticsSink
```

这样可以同时支持：

- CPU direct recorder；
- GPU indirect recorder；
- compute dispatch recorder；
- native render pass recorder；
- null backend deterministic recorder。

## 7. FrameGraph lowering

### 7.1 唯一 lowering 路径

```text
FeatureCatalog
  -> FeatureSelection
  -> Selected PassBinding
  -> ResourceKey binding
  -> RenderGraph handles
  -> ExecutionPlan
  -> command recording
```

`RenderGraph` 只接收已经选择好的 pass 和资源，不重新进行 feature selection，也不重新解释材质语义。

### 7.2 资源声明单一事实源

禁止以下重复：

```text
PassTemplate ResourceUse
        + frame.rs 手写另一份 access list
        + shader/bind-group 再隐式读取一份
```

目标是：

```text
PassTemplate ResourceUse
  -> lowering validation
  -> graph access declaration
  -> barrier / lifetime / alias
  -> recorder-resolved handle
```

Pipeline Recipe 的 binding contract 可以增加更严格的约束，但不能减少 semantic pass 的资源声明。

### 7.3 显式 pass instance 替代 secondary map

当前 geometry pass 和 surface-material pass 的关系不应通过 pipeline id map 表达。目标结构为：

```text
OpaqueGeometryPassInstance
  writes: position, normal, albedo, depth

SurfaceMaterialPassInstance
  reads: depth
  writes: surface_id, surface_data, material_channels
```

两者可以被 compiler：

- 保持为两个 raster pass；
- 在后端支持且契约允许时合并；
- 在不同质量档中替换为 visibility/material resolve 路径；
- 在移动 TBDR 上使用 native render pass 合并。

Queue 不需要知道上述选择，只需把 Work Item 引用到正确的 pass instance。

## 8. 性能设计

### 8.1 静态结构与动态数据分离

Render pass 系统必须分成 cold path 和 hot path：

| Cold path | Hot path |
|---|---|
| feature selection | GPU Scene dirty range |
| pass validation | visible/cluster count |
| pipeline recipe | material parameter update |
| topology compile | indirect arguments |
| alias/barrier plan | work item payload |
| pass merge decision | command recording data |

结构稳定时，不能每帧重新做完整 pass selection、recipe validation、拓扑排序和 alias analysis。

### 8.2 `ExecutionPlan` cache

建立结构缓存，但不新增图编译器。缓存 key 至少包括：

```text
PlanCacheKey
  feature_selection_digest
  pass_template_digest
  resource_shape_digest
  capability_profile
  quality_profile
  view_layout
  shader_package_digest
  device_generation
```

缓存内容包括：

- surviving pass order；
- culling roots 和 liveness；
- queue batches；
- barrier plan；
- alias plan；
- attachment merge groups；
- recorder table layout。

动态 buffer 内容、物理资源 id、对象可见列表和当前 frame index 不进入结构 key。

### 8.3 数据布局

Pass table 和 Work table 应采用 dense index/SoA 友好的布局：

- semantic identity 用稳定 key；
- runtime 用 checked dense index；
- pass metadata、resource access、recipe reference 分列保存；
- work item 的 geometry/material/instance/sort 字段按消费阶段分组；
- 不在每个 draw 上复制完整 `PassDescriptor`；
- 不用线性扫描所有 material pass set 来找匹配项。

`PassKey`、`ResourceKey`、`ResourceId`、`FramePassInstanceId` 必须明确区分，不能用裸 `u32` 互相替代。

### 8.4 CPU/GPU 工作分工

建议按能力分层，而不是一开始强制 GPU-only：

```text
Level 0: CPU visible work + CPU queue
Level 1: CPU visibility + GPU indirect draw
Level 2: GPU culling/binning + GPU indirect draw
Level 3: GPU work generation + multi-domain execution
```

所有层级使用相同 `PassKey -> FramePassInstance` contract。这样低能力设备走 CPU fallback，高端设备走 GPU Work Graph，不产生另一套 pass 语义。

### 8.5 Pass merge

Pass merge 必须是编译器的可验证优化，不是 feature 代码自行合并。两个 raster pass 只有同时满足以下条件才能合并：

1. attachment format、sample count 和 viewport compatible；
2. load/store、depth state 和 subresource range compatible；
3. 中间资源没有需要外部可见的状态转换；
4. shader side effect、UAV、atomic 和 feedback loop 不冲突；
5. merge 不改变 culling、diagnostics 和 temporal semantics；
6. backend capability 和 profile 允许该合并。

桌面、移动 TBDR、WebGPU 和原生 Vulkan/D3D12/Metal 可以有不同 merge policy，但 semantic pass 不变。

### 8.6 Async compute 与多队列

PassTemplate 只声明逻辑 `QueueClass` 和 async eligibility；实际是否异步由 backend profile 决定。

必须比较：

- queue submission overhead；
- cross-queue wait 数量；
- overlap ratio；
- GPU idle gap；
- transient memory peak；
- power/thermal cost。

如果统一队列更快，必须允许 profile 将 Compute pass 降级到 Graphics queue，不改变 pass identity。

### 8.7 瞬态别名的真实性

Alias plan 只有在 executor 真正将资源绑定到 placed/transient allocation 时才产生显存收益。只计算 `AliasPlan` 而仍为每个资源独立创建对象，不得计入性能完成度。

验收必须包含：

- peak transient bytes；
- alias saved bytes；
- 最大并发 live resource bytes；
- resize/recovery/in-flight 生命周期；
- backend 不支持 placed resource 时的安全退化。

## 9. 画质与效果设计

Pass 系统本身不创造画质，但必须保证高质量路径可以稳定表达。

### 9.1 高质量功能使用替代组

同一个语义功能可以有多种实现：

```text
GlobalIllumination
  RayQuery -> DDGI -> SSGI -> baked/fallback

Reflection
  RT -> probe -> SSR -> rough fallback

Shadow
  virtual pages -> cached atlas -> cascades -> contact fallback
```

替代项必须共享：

- 输出资源语义；
- temporal/history contract；
- object/material identity；
- diagnostics keys；
- quality policy。

替代项不能只在 shader 内部静默切换，否则 Graph 无法知道资源、成本和历史状态变化。

### 9.2 Temporal contract

带历史的 pass 必须声明：

- history resource key；
- frame lag；
- 首帧 fallback；
- resize/camera cut/device recovery invalidation；
- motion/depth/normal identity requirements；
- history publication point。

TAA、SSR、GI、volumetric、exposure 和 denoise 不得各自维护隐式 history 生命周期。

### 9.3 材质响应与 frame pass 分离

PBR、NPR、custom response 是 response axis，不应自动生成三条独立几何管线。只有当它们具有不同资源输出、不同执行时序或不同 attachment contract 时，才声明额外 frame pass。

这样可以保持：

```text
shared geometry / visibility / velocity / history
  + response-specific shader recipe
  + explicit composition pass when required
```

## 10. 可扩展设计

### 10.1 新增功能的标准流程

新增一个渲染功能必须经过：

1. 注册 namespaced `FeatureId` 和 `PassKey`；
2. 声明 `FeatureDefinition`、variants、services 和 `PassTemplate`；
3. 声明资源 owner、scope、lifetime 和 access；
4. 提供 Pipeline Recipe / shader package binding；
5. 提供 recorder；
6. 提供 capability/quality alternative；
7. 通过 graph lowering、null backend 和 GPU/image 验收。

核心 crate 不应为每个功能修改 central enum 或 central switch。

### 10.2 域扩展

Surface、Particle、Volume、Hair、Decal、Water 都使用同一套 pass contract，但可以有不同 domain payload 和 recorder。

域不应各自拥有：

- 独立的资源 hazard solver；
- 独立的 pass id namespace；
- 独立的 pipeline identity 规则；
- 独立的 quality fallback 机制。

### 10.3 版本和兼容

每个可持久化或可缓存的 Pass contract 必须有：

- schema version；
- semantic digest；
- package/binding digest；
- resource contract digest；
- invalidation reason；
- migration or fail-closed policy。

旧 package 不得静默映射成新 pass。无法证明 identity、resource contract 或 permutation 一致时必须拒绝并提供诊断。

## 11. 可维护性与诊断

### 11.1 一个 pass 的完整可追踪链

诊断和 capture 必须能从任意 GPU 命令反查：

```text
command
  -> recorder
  -> PipelineRecipeId
  -> SelectedPassId
  -> PassKey
  -> FeatureVariant
  -> ResourceUse / WorkItem
```

每帧至少记录：

- declared/surviving/cancelled pass count；
- pass culling reason；
- pass merge groups；
- queue and wait edges；
- barrier count/type；
- transient peak/alias savings；
- work item count and overflow；
- pipeline cache hit/miss；
- recorder CPU time；
- GPU timestamp per pass or merged group。

### 11.2 失败必须 fail-closed

以下情况不得用白色材质、伪造 pass 或错误 attachment 静默继续：

- missing PassBinding；
- duplicate PassKey；
- package digest mismatch；
- recipe attachment mismatch；
- missing recorder；
- resource contract mismatch；
- frame/view generation mismatch；
- stale history；
- indirect work overflow。

可使用显式 fallback，但必须是已声明、可诊断、可计数的替代 pass。

### 11.3 测试分层

| 层级 | 目标 |
|---|---|
| Static contract | PassKey、资源 owner、queue、dependency、alternative 唯一性 |
| Selection | capability/quality 选择确定性、fallback 和 digest |
| Pipeline binding | package、permutation、attachment、bind-group 一致性 |
| Lowering | Fabric contract 到 RenderGraph access 的逐项一致 |
| Null executor | command sequence、pass order、culling、merge、barrier |
| Direct/bin parity | 两条 Queue 路径共享 PassBinding 和 PipelineRecipe |
| GPU slice | 实际 draw/dispatch、resource state、readback |
| Image parity | 参考帧、跨质量档、history invalidation、fallback |
| Performance | P50/P95/P99 CPU/GPU、VRAM、barrier、cache、submission、power |

## 12. 迁移方案

### S0 · 契约冻结

产物：术语、identity、authority matrix、禁止事项、acceptance fixture。

要求：

- 不改画面行为；
- 不新增第三个 graph compiler；
- 明确 `PassKey`、`ResourceKey`、`ResourceId`、`PipelineRecipeId`、`FramePassInstanceId` 的类型边界。

### S1 · 保留语义身份

将 `FeaturePassBinding.pass_key` 贯穿到 app-local binding、scene registry、queue request 和 diagnostics。所有通过 module/permutation/phase 反向匹配 pass 的路径改为通过稳定 identity 查询。

### S2 · Pipeline Recipe 重构

将 `pipeline_pass.rs` 的职责收窄为：

- Pipeline Recipe；
- shader package provenance；
- fixed-function/attachment signature；
- bind-group/recorder contract。

删除固定单 pass/三 pass shape 校验；`PassRole` 不再作为通用扩展入口。

### S3 · Opaque vertical slice

只迁移一条生产链：

```text
visible surface
  -> opaque geometry/GBuffer pass
  -> surface material pass
  -> lighting/identity pass
  -> composition/present
```

direct draw、bin draw 和 null backend 必须共同消费同一份 PassBinding。

### S4 · 显式 Frame Pass Instance

删除 secondary pipeline map。每个实际执行 pass 都有显式 instance；Queue Work 只持有 instance reference。`frame.rs` 不再重复维护与 PassTemplate 相同的 access semantics。

### S5 · 其他 pass producer 迁移

按风险顺序迁移：

1. clear/transfer/present；
2. post-process；
3. TAA/history/upscale；
4. shadow/visibility；
5. lighting/GI/reflection；
6. particle/volume/hair/decal/water/custom。

每迁移一类，必须删除该类旧的 pass identity 或明确标记为测试/兼容入口。

### S6 · 性能和后端优化

在行为 parity 成立后再启用：

- topology/ExecutionPlan cache；
- GPU indirect/work generation；
- pass merge/native render pass；
- transient alias backend consumer；
- async compute/profile-driven multi-queue；
- recorder parallelization。

这些优化不能反向改变语义 Pass contract。

## 13. 验收标准

### 13.1 正确性

必须满足：

1. 一个 `PassKey` 在一个 selection 中至多对应一个 active binding；
2. 所有 active binding 都有唯一 package、recipe 和 recorder；
3. `PassTemplate` 的每条 `ResourceUse` 都能在 RenderGraph lowering 中找到对应 access；
4. direct/bin/CPU/GPU path 使用同一个 semantic pass 和 pipeline recipe；
5. geometry/material secondary 关系不再依赖 pipeline id map；
6. pass culling、merge、fallback 都能被 diagnostics 解释；
7. device recovery、resize、quality switch、shader reload 后不会使用旧 generation contract。

### 13.2 视觉效果

至少覆盖：

- opaque surface；
- split response/composition；
- transparent 或 alpha-test；
- shadow/lighting input；
- TAA/history invalidation；
- multi-camera；
- fallback quality path；
- null backend 与真实 GPU command parity。

局部 shader、单 kernel 或单 pass readback 不能替代主帧图像验收。

### 13.3 性能

必须在相同硬件、场景、分辨率、质量和 backend 下对比旧路径与新路径，记录：

- pass setup/selection/compile P50/P95/P99；
- queue/work generation P50/P95/P99；
- command recording 和 submission P50/P95/P99；
- GPU pass/merged group timestamps；
- transient peak 和 alias saved bytes；
- barrier 数量和跨队列 wait；
- PSO/package cache hit/miss；
- upload bytes、descriptor updates、indirect overflow；
- VRAM、功耗和温度稳定性。

目标不是单帧平均更快，而是减少 P95/P99 尖峰，并且在增加 pass、view 或对象量时保持可预测增长。

### 13.4 维护性

验收必须包含：

- 新增一个 custom pass 不修改 central pass enum；
- 新增一个 fallback 不修改 graph compiler；
- 新增一个 domain 不复制 hazard solver；
- 删除一个 pass 后不会留下 recorder、binding 或 resource 的悬挂注册；
- pass capture 能从 command 反查到 Feature/Variant/PassKey/Recipe/ResourceUse；
- package、contract、schema 变化能够 fail-closed 并给出迁移诊断。

## 14. 风险与控制

| 风险 | 控制措施 |
|---|---|
| 新旧 pass identity 并存 | S1 后禁止新代码使用旧 identity 查询 |
| 迁移时画面回归 | 每个阶段保留 null + GPU + image parity fixture |
| pass merge 改变结果 | merge 只作为 compiler optimization，并有开关和对拍 |
| GPU-driven 隐藏错误 | CPU reference work generation 与 GPU readback parity |
| async compute 反而变慢 | profile-driven policy，默认可退化单队列 |
| alias 生命周期错误 | completion-gated owner、resize/recovery/in-flight 测试 |
| enum 再次膨胀 | 新能力必须使用 namespaced PassKey/FeatureCatalog |
| 设计文档超过实际实现 | 每个阶段单独记录 source evidence、test evidence 和未完成项 |

## 15. 禁止事项

1. 禁止用 `PassRole` 继续承载所有新功能；
2. 禁止用 pipeline id、数组位置或 render phase 作为语义 pass identity；
3. 禁止让 `frame.rs` 和 `PassTemplate` 各维护一份资源依赖事实；
4. 禁止为 direct、bin、GPU-driven 各建一套 pass contract；
5. 禁止把 shader permutation、quality tier 和动态 workload 混进同一个 PSO key；
6. 禁止在没有 profile 数据时宣称 async compute、pass merge 或 aliasing 带来收益；
7. 禁止用 `NEVER_CULL` 覆盖所有语义 pass 来逃避 liveness contract；
8. 禁止用局部 kernel、单 pass 测试或 CPU-only 计划推断完整主帧完成；
9. 禁止保留一个只计算 alias metadata、但 executor 永不消费的“性能完成”声明；
10. 禁止把业务对象、Character/Weapon/Health 等项目假设写入通用 Pass contract。

## 16. 预计工程范围

只计算 Pass 系统，不包括新 GI、Work Graph 算法或新画质算法：

| 阶段 | 估计 |
|---|---:|
| S0–S1 契约和 identity 收口 | 2–3 人周 |
| S2 Pipeline Recipe | 2–4 人周 |
| S3 Opaque vertical slice | 3–5 人周 |
| S4 显式 Frame Pass Instance | 3–5 人周 |
| S5 既有 producer 迁移 | 5–10 人周 |
| S6 性能优化和完整验收 | 5–10 人周 |

总量约 `20–37 人周`。两名熟悉 Rust/RHI/RenderGraph 的工程师，合理日历范围约 `3–6 个月`。如果只完成 S0–S4 并保留其他 producer 的旧入口，可在 `6–12 周` 形成可运行的第一版。

该估计不包含：

- 新的 GI、SSR、VSM、TAA 或材质算法；
- 新的 GPU culling/cluster 算法；
- 编辑器 authoring UI；
- 跨厂商性能调优的长期周期；
- 由当前并行未提交修改引起的额外冲突处理。

## 17. 最终裁决

Pass 系统的最终形态不是“更大的 PassDescriptor”，而是：

```text
Feature Catalog / Render Fabric
  -> Semantic PassTemplate
  -> Selected PassBinding
  -> Pipeline Recipe
  -> Frame Pass Instance
  -> RenderGraph ExecutionPlan
  -> Queue Work / GPU Work
  -> Backend command submission
```

性能来自结构缓存、数据布局、批处理、GPU work generation、资源别名和可验证的 pass merge；效果来自共享材质/场景/时序契约及明确的高质量替代路径；扩展性来自 namespaced semantic identity 和 feature alternatives；维护性来自单一资源契约、稳定 identity、fail-closed 校验和分层验收。

第一实施切片必须是 `Opaque Surface -> Material -> Lighting/Present`，并同时证明：

1. direct/bin 使用同一个 `PassKey` 和 Pipeline Recipe；
2. `PassTemplate` 是资源依赖唯一事实源；
3. geometry/material pass 不再依赖 secondary pipeline map；
4. RenderGraph lowering、null command 和真实 GPU 结果一致；
5. 旧路径可以在 parity 后删除，而不是永久保留为第二套生产 Pass 系统。
