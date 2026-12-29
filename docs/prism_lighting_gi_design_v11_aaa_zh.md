# Prism 原生 Light / Shadow / GI / Reflection 总体设计 v11

> 日期：2026-10-20
> 继承：`docs/prism_lighting_gi_design_v10_execution_zh.md`
> 适用范围：Prism 通用实时 3D 渲染器、编辑器预览、离屏 capture、未来 reference renderer
> 文档性质：破坏性升级后的目标架构、实施合同和验收规格；不是功能完成声明。
> 状态规则：只有代码、自动化测试、真实 GPU 中间结果、HDR 图像和性能原始数据可以把某项从“目标”提升为“已完成”。

## 0. 结论：缺的不是一个 LightPlugin，而是一整个照明产品域

Prism 当前已经有一批灯光、阴影、面积光、VSM、IBL、ReSTIR 和 composition 相关代码，但这不等于已经拥有生产级 Light System。

真正缺少的是一条唯一、可解释、可回放、可扩展的数据链：

```text
作者输入 / 导入 / 运行时命令
        ↓
Canonical Lighting Scene
  Light / Emitter / Environment / Geometry / Material
        ↓ validate + normalize + journal + revision
Immutable Scene Snapshot + SceneDelta
        ↓
GPU Scene Reconcile
  stable table / distribution / acceleration / residency
        ↓
Per-view Planner
  capability + quality + budget + history + importance
        ↓
Lighting Work Graph
  direct → shadow → diffuse GI → reflection → reconstruction
        ↓
Scene-linear HDR Composition
        ↓
exposure → display/output transform → present / EXR / capture
        ↓
Receipt + Explain + Telemetry + Replay
```

v11 的核心判断是：

1. `LightScene` 只能是 canonical scene 的一个域，不能独自承担 GI、发射体、环境和材质命中。
2. Light、Shadow、GI、Reflection 必须共享 identity、revision、capability、budget 和 evidence 协议，但不能共享没有定义过的 estimator、PDF、history 或物理语义。
3. 所有 provider 都必须在 Build/Plan 阶段被选定；Execute 阶段不得临时换算法、扩大预算或偷偷创建 fallback。
4. “AAA”只能表示一组可测的内容规模、硬件、分辨率、质量档、帧时间和图像误差，不能作为功能名或性能口号。
5. Bevy 可以在迁移期间作为资源/ECS/RHI 适配层，但 Bevy Light、Bevy PBR 和 Bevy RenderGraph 不能继续是 Prism 的照明权威。

## 1. v10 → v11：本版做的关键升级

| 领域 | v10 的基础 | v11 的收敛决策 |
|---|---|---|
| 场景权威 | 四个照明域共享 identity/revision | 升级为 `CanonicalLightingScene`，所有 mutation、journal、snapshot 和 delta 只有一个 owner |
| 执行流 | direct/shadow/GI/reflection 的主链已经定义 | 固定为 `Build → Plan → Execute → Resolve → Evidence` 五阶段，禁止跨阶段隐式写回 |
| Light API | 强单位、稳定 handle、面积光语义 | 增加 contribution mask、linking、mobility、cookie/IES、更新策略和 author-facing explain |
| Direct | exact clustered + stochastic many-light | 用 overlap、visibility cost、source type、material cost 和 budget 联合选择，不再只按灯数切换 |
| Shadow | provider、VSM、atlas、caster epoch | allocation identity、稳定 slot、dirty caster epoch、coarse fallback 成为硬契约 |
| GI | screen/world/probe 三层 coverage | 增加 `RadianceQuery`、共同 target/PDF、环境 miss、动态几何失效和非黑 fallback 门禁 |
| Reflection | SSR/world/probe/environment 回退链 | 按 roughness、view、历史和命中置信度分配预算；禁止万能 history 和最后一步黑色清屏 |
| 性能 | P50/P95/P99 原则 | 三本账：CPU/GPU/VRAM；预算是计划准入条件，不是执行完后的统计 |
| 易用性 | profile、Explain、debug view | 以意图为中心的作者 API，自动显示 provider、成本、影响范围和降级原因 |
| 维护性 | ABI、oracle、capture | provider manifest、contract test、golden image、failure injection、layering lint 组成发布门槛 |
| 迁移 | 删除 Bevy Light authority | 删除旧 registry、双写和隐式 extraction；保留单向导入适配器，验证后删除 |

## 2. 目标、非目标和“顶级 AAA”的可执行定义

### 2.1 产品目标

首个生产基线必须同时具备：

- Directional、Point、Spot、Rect、Disk、Capsule/Line、Environment、Emissive Mesh 八类发光语义；
- 显式物理单位、色彩空间、色温、IES/cookie、source extent、贡献域和 mobility；
- 同一份 canonical scene 可被实时、编辑器、离屏 capture、低端 fallback 和 reference renderer 消费；
- 稳定 handle/generation、domain revision、dirty range、GPU submission proof、device recovery；
- direct、shadow、GI、reflection、volume 和透明路径的明确 support/fallback 矩阵；
- 画质、帧时间、显存、上传量、页驻留和历史稳定性可观测；
- 每个拒绝、延迟、降级、缺页、历史失效和不支持材质都有结构化 reason；
- 真实 GPU 中间结果与 HDR 输出可 capture、可重放、可回归。

### 2.2 首个生产基线不承诺

以下能力可以作为 provider 或独立产品阶段，但不能反向污染基础 Light API：

- Nanite 等价的通用虚拟几何；
- 所有透明、毛发、水、云和体积天气的统一高质量 GI；
- 跨厂商一致的硬件 RT 性能；
- 电影级离线路径追踪、路径引导、谱渲染和机器学习降噪；
- 任意硬件、任意场景、任意分辨率下固定的“AAA 帧时间”；
- 把某个第三方算法名直接当成 Prism 的场景权威。

### 2.3 AAA 的验收定义

只有在指定硬件、API、驱动、分辨率、内部比例、场景哈希、相机路径、质量档和随机种子下，以下指标都可复现，才能称为某一 profile 的 AAA 基线：

| 维度 | 必须有的证据 |
|---|---|
| 画质 | HDR/SDR 图像、固定相机路径、reference 对照、误差与已知偏差 |
| 性能 | GPU/CPU P50、P95、P99、最大值、hitch 原因 |
| 规模 | 可见灯、重叠灯、灯型、阴影比例、材质复杂度、三角数 |
| 稳定性 | 相机移动、caster 移动、材质修改、streaming、device recovery |
| 资源 | resident/peak VRAM、上传字节、页 miss、history 和缓存占用 |
| 降级 | capability、预算、显存不足时的单调性和 Explain 输出 |
| 工程 | contract test、GPU capture、replay、失败注入、跨后端矩阵 |

## 3. 参考优秀产品：借鉴结构，不复制边界

### 3.1 Unreal Engine：分层覆盖和虚拟化阴影

借鉴：screen trace 与 world representation 的互补、GI/反射共享场景查询、虚拟阴影页、按需驻留、缓存和 scalability profile。

不复制：不把 Lumen Scene、Distance Field、Virtual Shadow Map page 或某种虚拟几何形式暴露为 Prism 上层语义。Prism 上层只表达光源、辐射、可见性、质量和预算；representation 由 provider 选择。

### 3.2 Unity：Adaptive Probe Volume 的空间自适应

借鉴：按几何密度和光照变化分级 brick、streaming、sky occlusion、scenario、validity 和可视化工具。

不复制：Probe/brick 只是低频 radiance provider，不得成为所有 GI、direct 或 reflection 的混合垃圾桶。probe residency、leak risk、stale read 和 scenario revision 必须可诊断。

### 3.3 NVIDIA ReSTIR / RTXDI：采样库不拥有场景

借鉴：候选生成、proposal PDF、reservoir、时空复用以及 many-light 预算解耦。

不复制：ReSTIR/RTXDI 不是 Light API、GI API 或 GPU scene owner。reservoir 必须保存 source identity、generation、revision、measure、PDF、target、history key 和 confidence；偏差必须登记。

### 3.4 时域重建和降噪：信号专治

阴影、漫反射 GI、镜面反射、体积和透明的噪声频率与失效原因不同。v11 禁止万能 history、万能 blur、万能 clamp。每种 signal 拥有独立的 history key、accept/reject、variance、clamp 和预算。

### 3.5 Prism 的最终取舍

| 问题 | Prism 方案 |
|---|---|
| 少量/低重叠灯 | clustered exact |
| 大量/高重叠灯 | stochastic many-light / ReSTIR provider |
| 大世界阴影 | conventional、virtual page、ray visibility 分层 |
| 低频间接光 | adaptive probe/cache + environment |
| 屏幕内细节 | screen GI / SSR，明确 screen-space 边界 |
| 屏幕外补盲 | world trace、probe、environment fallback |
| 平台差异 | CapabilityGraph + profile recipe |
| 内容变化 | stable identity + revision + 局部失效 |
| 质量变化 | BudgetLedger + hysteresis + minimum residency |

## 4. 总体架构：五阶段、六个权威域

### 4.1 五阶段

```text
Build
  canonical validation / normalize / journal / snapshot / delta
      ↓
Plan
  capability / quality / budget / importance / history / residency
      ↓
Execute
  reconcile resources / encode passes / submit / record proof
      ↓
Resolve
  reconstruction / HDR composition / exposure / display transform / present
      ↓
Evidence
  receipt / telemetry / debug view / capture / replay / benchmark
```

硬规则：

- Plan 之后的 Execute 只能读取不可变 plan 和已确认的 revision；
- Execute 不得写 canonical scene，不得扩大预算，不得新建作者级灯；
- Resolve 不得重新计算灯光物理意义，不得私自 gamma、tone map 或重复曝光；
- Evidence 只能观察和记录，不能为了通过指标修改实际结果。

### 4.2 六个权威域

```text
LightScene        analytic / extended light
EmitterScene      emissive mesh / primitive / triangle distribution
EnvironmentScene  sky / atmosphere / environment map / miss radiance
GeometryScene     mesh / instance / visibility / AS or BVH representation
MaterialScene     material IR / texture / BSDF / emission authority
ViewScene         camera / output / quality / history / capture policy
```

它们共享：

```text
SceneIdentity / DomainRevision / DeviceGeneration / Capability / Budget / Explain
```

它们不共享：

```text
estimator / PDF measure / visibility rule / history / temporal filter / physical unit
```

### 4.3 唯一变更传播图

```text
AuthorCommand / Import / RuntimeMutation
        ↓
Validate + Normalize
        ↓
CanonicalMutation + JournalEntry
        ↓
DomainRevision + SceneDelta
        ↓
AffectedRange / AffectedCell / AffectedHistory
        ↓
GPU Reconcile + Planner Invalidation
        ↓
FrameLightingPlan
```

每一条 delta 必须说明：

- domain、handle、generation、revision；
- 受影响的 GPU table、distribution、cluster、page、brick、reservoir 和 history；
- 是局部更新、局部失效还是 epoch 级失效；
- 如果上传或执行失败，pending frontier 如何保留；
- 如何在 capture/replay 中重建相同结果。

## 5. Canonical Light Scene 与作者 API

### 5.1 作者只表达意图

示意 API：

```rust
let light = lighting.add(
    Light::spot()
        .intensity(Candela::new(1_500.0))
        .inner_angle(Degrees::new(18.0))
        .outer_angle(Degrees::new(25.0))
        .ies(profile)
        .shadow(ShadowRequest::Auto)
        .contributes(Contribution::DIRECT | Contribution::SPECULAR)
        .mobility(Mobility::Dynamic)
        .linking(LightLink::Group("hero")),
)?;
```

规则：

- `Candela`、`Lumens`、`Lux`、`Nits`、`EV100` 等必须是不同类型或不同方法；
- `f32` 不能同时承载不同单位；
- 色温、色域、IES、cookie、source extent、light function、barn door、贡献域和 linking 可独立修改；
- runtime 对 NaN、Inf、负值、非法 cone、退化 basis、无效 resource handle 直接拒绝；
- 编辑器可以做可恢复 clamp，但必须产生 warning 和修正后的 canonical value；
- `Auto` 只表示 Planner 选择 provider，不能表示“没有明确结果”；
- mobility 只定义更新/缓存语义，不直接硬编码某个 shadow 或 GI 算法。

### 5.2 八类发光语义

| 类型 | 作者单位 | Direct provider | Shadow provider | GI/Emitter 参与 |
|---|---|---|---|---|
| Directional | lux、角直径 | clustered / directional exact | clipmap/VSM/ray | indirect 可选 |
| Point | candela、source radius | clustered exact / stochastic | cube/octa/ray | 可选 |
| Spot | candela、内外锥、IES | clustered exact / stochastic | projected/VSM/ray | 可选 |
| Rect | nits/lumens、basis | area exact/stochastic | sampled visibility/ray | 可作为 emitter |
| Disk | nits/lumens、半径 | area exact/stochastic | sampled visibility/ray | 可作为 emitter |
| Capsule/Line | nits/lumens、端点/半径 | analytic/stochastic | ray/contact/近似 | 可作为 emitter |
| Environment | sky/map/atmosphere | environment distribution | sky occlusion/world visibility | miss radiance |
| Emissive Mesh | 材质 emission | emitter sampling | sampled/ray | primary emitter |

Rect、Disk、Capsule 的 deterministic sample estimator 不得自动命名为“生产级面积软阴影”。只有完成逐样本 visibility、PDF/measure、CPU oracle、GPU image diff 和高 overlap benchmark 后，才能进入对应生产 profile。

### 5.3 稳定身份和句柄

```text
SceneIdentity { lineage, sequence, epoch }
StableHandle  { table, slot, generation }
ResourceKey   { handle, content_revision, device_generation }
HistoryKey    { signal, surface, material, light_epoch, env_epoch,
                view, extent, scale, sample_pattern, algorithm_revision }
```

slot 复用必须遵循：

1. 写入 neutral payload；
2. 等待相关 queue 的 completion proof；
3. 增加 generation；
4. 再分配给新资源；
5. 让旧 handle、旧异步结果、旧 page、旧 reservoir 和旧 history 结构化失效。

## 6. GPU Scene 与上传事务

### 6.1 分表

```text
DirectionalTable
PunctualTable
AreaTable
EmitterTable
EnvironmentTable
ShadowSourceTable
LinkingTable
```

分表的目的是让 payload、访问模式和 residency 边界清晰，不是让每个模块拥有第二份灯光真值。所有分表更新由同一个 `LightingUploadPlan` 统一提交和确认。

### 6.2 事务状态机

```text
read canonical frontier
→ reconcile dirty ranges
→ freeze immutable UploadPlan
→ validate ABI / capacity / device generation
→ stage/write
→ record GPU work
→ submit
→ SubmissionReceipt
→ exact-plan acknowledge
→ completion proof
→ retirement / recycle
```

必须满足：

- 旧 plan 不能确认新 revision；
- skipped frame、surface acquire failure、pre-submit error 不推进 acknowledged frontier；
- present failure 和 GPU submission success 分开记录；
- partial table failure 不能静默确认其他表；
- compaction 必须输出 remap 或 epoch invalidation；
- device recovery 增加 `device_generation`，所有旧 GPU resource 和 history hard reset，从 canonical snapshot 重建；
- Execute 不允许无界增长池，也不能把资源耗尽转成 silent fallback。

### 6.3 ABI 规则

- Rust/IDL 是唯一 ABI 源，shader 结构由生成或校验得到；
- CI 检查 size、alignment、offset、stride、layout hash、neutral payload 和 ABI version；
- payload 的 kind、flags、source identity、revision 必须显式存在；
- 零值、魔法数字和“全零代表无效”不得替代结构化 validity。

## 7. Unified Planner：能力、质量、预算和重要性

### 7.1 CapabilityGraph

能力节点包括：

```text
backend/API
shader model
storage/texture limits
subgroup/atomics
indirect dispatch
bindless/residency
ray query / AS
timestamp
async queue 实际并发
格式和压缩支持
```

provider 必须声明：

```text
required capabilities
preferred capabilities
fallback providers
resource limits
determinism behavior
known bias / unsupported cases
```

“代码能编译”不等于“设备支持”。没有真实 capability probe 的 provider 不能进入 `Selected`。

### 7.2 QualityProfile

质量档是 Planner 输入，不是编译常量。每档至少定义：

```text
internal resolution / DRS range
max visible lights / overlap policy
shadow page budget / map resolution
GI provider / rays or samples / update cadence
reflection provider / roughness split
history length / clamp / reset policy
VRAM ceiling / upload ceiling
determinism / capture mode
```

质量档之间必须满足单调降级：更低档只能减少范围、样本、更新频率、分辨率或模型精度；不能增加能量、制造黑洞、改变作者单位或改变有效灯的排序语义。

### 7.3 BudgetLedger

每个 view 维护三本账：

```text
CPU ledger: extract / build / plan / encode / submit
GPU ledger: direct / shadow / GI / reflection / reconstruction / present
VRAM ledger: persistent / transient / upload / residency / reserve
```

每个 pass 申报：

```text
estimated_cpu_us / estimated_gpu_us
transient_bytes / persistent_bytes / upload_bytes
lights / samples / rays / candidates / pages / bricks
quality_gain / known_bias / fallback
sync dependencies / async eligibility
```

超预算顺序固定为：

1. 剔除没有屏幕影响的 tile/cluster；
2. 降低远处或低重要性更新频率；
3. 降低 sample/ray/page 或内部分辨率；
4. 切换到更便宜 provider；
5. 局部拒绝并使用明确的低频/环境 fallback；
6. 只有项目 policy 明确要求时才整帧失败。

### 7.4 PlanDecision

```rust
enum PlanDecision<T> {
    Selected(T),
    Degraded { from: T, to: T, reason: PlanReason },
    Deferred { until: FrameId, reason: PlanReason },
    Rejected { reason: PlanReason },
}
```

`PlanReason` 必须稳定、可序列化、可在编辑器展示，例如：

```text
MissingCapability
TransientBudgetExceeded
PersistentMemoryExceeded
ShadowPoolExhausted
HistoryInvalid
MaterialUnsupported
SourceDistributionStale
DeviceGenerationMismatch
PageRequestOverflow
MissingDynamicCasterEpoch
```

provider 切换必须有 hysteresis、最小驻留帧数和变更速率限制，避免 exact/stochastic、SSR/world、map/VSM 每帧抖动。

## 8. Direct Lighting 和 many-light

### 8.1 Exact clustered path

```text
view culling
→ tile/cluster light list
→ kind/material bins
→ direct evaluate
→ shadow visibility
→ contribution mask
```

适用：低到中等 overlap、确定性模式、低端 profile 和没有高级 RT 能力的设备。

overflow 不得静默截断。可选择扩大临时列表、分批执行、切 stochastic 或拒绝低优先级贡献，但必须把结果写入 Explain 和 telemetry。

### 8.2 Stochastic many-light

```text
source distribution / light tree
→ candidates
→ proposal PDF
→ target evaluation
→ temporal/spatial reuse
→ visibility
→ radiance + variance + confidence
```

reservoir 至少携带：

```text
source kind / slot / generation / source revision
measure / proposal PDF / target / weight sum / candidate count
surface identity / view identity / sample pattern
visibility revision / age / confidence
```

离散 PMF、面积测度、solid-angle PDF 和转换关系必须显式；没有 PDF、normalization、bias 和 support 声明的随机路径只能作为实验 provider。

### 8.3 Energy 和 contribution 规则

- direct、indirect、specular、volume 和 emitter contribution 使用独立 mask；
- 同一 emission 不能同时作为材质命中贡献和独立点光重复注能；
- exposure 只能在 HDR composition 之后应用一次；
- provider 只能产生 scene-linear radiance，不得输出 gamma 或 display-space 值。

## 9. Shadow System：从请求到可验证的 visibility

### 9.1 生命周期

```text
ShadowRequest
→ capability check
→ receiver demand
→ page/map allocation
→ caster epoch validation
→ depth render
→ visibility binding
→ filter/reconstruct
→ receipt + telemetry
```

depth draw、page table entry 和 GPU shadow record 必须引用同一个 `ShadowAllocationId`，禁止“深度画在 A 页、shader 查 B 页”的索引错配。

### 9.2 Provider 矩阵

| 灯型 | 高质量 | 中质量 | 保底 |
|---|---|---|---|
| Directional | virtual clipmap / ray visibility | cascaded/virtual reduced | conventional cascade |
| Spot | virtual perspective / ray | cached projected map | conventional map |
| Point | octa/cube virtual / ray | cached cube | conventional cube |
| Rect/Disk | sampled ray visibility | proxy/map/filter | hard/contact approximation |
| Capsule | ray/contact | analytic approximation | no shadow + explain |
| Emissive | sampled/ray | probe/cache | no direct visibility + explain |
| Environment | sky occlusion/world visibility | probe occlusion | environment radiance only |

传统 shadow map 不能伪称为真实面积软影；source size/angle 只有真正影响 visibility 时才可声明支持。

### 9.3 VSM / page contract

page key 至少包含：

```text
light_generation
projection_revision
caster_cell_revision
virtual_page_coordinate
quality_revision
device_generation
```

allocator 必须支持：

- receiver-driven demand；
- 确定性 priority；
- physical page pool；
- pin/evict；
- static cache 与 dynamic overlay；
- coarse fallback；
- missing-page policy；
- dirty caster tracking；
- request/hit/miss/allocation/eviction/residency 诊断。

动态 caster 的 transform、skinning、morph、material alpha 或 instance visibility 变化必须推进相关 caster epoch。缺少上游 epoch 时必须返回 `MissingDynamicCasterEpoch`，不能把缺失信息当作静态阴影继续使用。

## 10. RadianceQuery、Emitter 和材质真值

### 10.1 命中不等于辐射

软件 BVH、硬件 AS、SDF 或其他 geometry representation 只返回 hit，不拥有材质真值。命中身份至少包括：

```text
primitive_id
instance_generation
geometry_revision
material_id
material_revision
barycentric/local coordinate
```

命中后必须通过 `RadianceQuery` 获取：

- geometric/shading normal、tangent、UV；
- base color、roughness、metalness、IOR、transmission、opacity；
- emission 及纹理/颜色空间；
- BSDF/material closure 或受控 Material IR；
- two-sided、alpha、surface flags、light linking；
- support level 和 fallback reason。

常量 triangle radiance 只能用于骨架和契约测试，不能作为生产 emissive/GI 材质实现。

### 10.2 Emissive distribution

distribution 以 `area × luminance` 为基础，可按空间、材质重要性、方向和 streaming cell 分层。纹理、材质、实例 transform 变化只更新受影响 leaf/segment。

同一 emission 必须从同一份输入重算 proposal PDF、solid-angle PDF、visibility 和最终权重；不得出现 material hit、emitter sampling、probe bake 三条链各自拥有不同辐亮度真值。

## 11. GI：三层 coverage 加环境 miss

### 11.1 固定回退链

```text
screen hit with valid material
        ↓ miss / invalid / unsupported
world trace
        ↓ miss / over budget / unavailable
adaptive probe/cache
        ↓ miss / stale / invalid
EnvironmentScene miss radiance
```

这是一条有优先级的 coverage 链，不是无约束的线性相加。多个 estimator 同时贡献时，必须定义共同 target、support、PDF、MIS/resampling normalization 和 bias。

### 11.2 Screen GI

- 适合屏幕内几何的高频细节；
- 必须有 depth/normal/material identity 和 thickness 判据；
- screen miss 不能返回黑色作为“合理结果”；
- half-resolution、步数、rpp 和重建都由 BudgetLedger 决定；
- disocclusion、camera cut、material/light revision 触发 signal-specific history 失效。

### 11.3 World trace

- hit-time 必须回到 `RadianceQuery`；
- BVH/AS reorder 不能破坏 instance generation；
- ray miss 必须访问 `EnvironmentScene`；
- unsupported material 必须产生 support/fallback 诊断；
- 软件 RT、硬件 RT 和未来 radiance cache 只实现 `RadianceQuery`/trace contract，不拥有 canonical scene。

### 11.4 Adaptive Probe/Cache

probe/brick 至少保存：

```text
validity / relocation / classification
sky occlusion / leak risk / scenario
confidence / domain revision / residency
```

cache key 至少包含位置 cell、normal cone、material class、scene/light/environment revision 和 device generation。probe miss、stale read、streaming 缺页和 leak correction 必须可见。

### 11.5 GI 生产进入门

以下条件全部满足才允许进入默认生产 profile：

1. `RadianceQuery` 完整；
2. world miss → EnvironmentScene；
3. 固定样本 CPU oracle 与 GPU intermediate 对拍；
4. dynamic geometry、material change、cache stale rejection 通过；
5. 与 reference path 有固定时间误差报告；
6. 低预算档仍有非黑、能量受控、可解释的结果；
7. 真实 HDR 图像回归而非只验证 buffer 非空。

## 12. Reflection：按 roughness 和置信度分配预算

固定 coverage：

```text
explicit planar override
→ valid SSR/SSSR hit
→ world-space reflection trace
→ local probe with parallax correction
→ global EnvironmentScene
```

规则：

- roughness 同时影响 ray/cone、mip、sample rate、provider 和 denoiser；
- SSR 命中需要 depth/thickness、normal、material、edge 和 confidence 检查；
- reflection history 不得与 diffuse GI history 复用；
- miss 不得默认输出黑色；
- 半分辨率接缝由上采样和合成责任共同处理；
- planar reflection 作为显式 override 或水面特例，不污染通用 reflection provider；
- probe 必须做 parallax correction、validity 和 scenario 检查。

## 13. Temporal、重建和合成

### 13.1 Per-signal History

```text
HistoryKey {
    signal_kind,
    surface_id,
    instance_generation,
    material_revision,
    light_or_environment_epoch,
    view_id,
    projection_revision,
    render_extent,
    render_scale,
    sample_pattern,
    algorithm_revision,
}
```

每种 signal 单独记录：

```text
accept/reject
variance
clamp
disocclusion
confidence
ghosting proxy
response lag
```

camera cut、teleport、projection jump、device recovery 直接 hard reset；局部灯、材质、几何和 environment 变化按受影响范围 soft invalidate。

### 13.2 Scene-linear composition

```text
emission
+ direct diffuse/specular
+ indirect diffuse
+ indirect specular
+ participating media
→ pre-exposure inverse
→ exposure
→ display/output transform
→ UI/compositor policy
→ present / EXR
```

所有 lighting pass 输出 scene-linear HDR。任何 pass 不得私自 gamma、tone map 或重复曝光。SDR、HDR10 和 EXR 共享 scene-linear source，但使用不同 output transform。

## 14. 性能、内存和调度

### 14.1 不再使用孤立性能数字

“4096 灯”“4.3 ms”“60 FPS”必须绑定：

```text
hardware / API / driver
resolution / internal scale
visible lights / overlap / shadowed ratio
light type distribution
triangle/material complexity
camera path / scene hash / seed
quality profile
```

每个 benchmark 输出：

```text
CPU/GPU P50/P95/P99/max
VRAM resident/peak
upload bytes / dirty ranges
cluster overflow
shadow requested/resident/missed
GI rays/samples/probe hit rate
reflection hit rate/history acceptance
PSO miss / shader compile stall / queue wait
thermal/power state / hitch source
```

### 14.2 调度原则

- Build 生成 compact work list，避免 Execute 遍历无影响资源；
- direct、shadow、GI、reflection 只在有真实依赖时并行；
- async queue 是否有效由 capability probe 和 telemetry 证明，不能凭 API 名称假设；
- DRS 先调内部分辨率和低重要性更新，再切 provider；
- page/brick/AS/cache 池在 Build 阶段准入，禁止 Execute 无界扩容；
- P95/P99 超限时优先减少局部贡献和更新压力，不允许静默关闭全部 lighting。

### 14.3 资源池

```text
Light/Emitter pool
Shadow page/map pool
Probe/cache pool
Trace/AS pool
History pool
Transient scratch pool
Capture/readback pool
```

每个池都要有 hard ceiling、soft watermark、eviction policy、degraded policy 和 Explain reason。

## 15. 易用性和编辑器体验

作者需要理解的只有：

- 光源类型和单位；
- 影响范围与贡献域；
- 阴影质量意图；
- mobility/update policy；
- 是否允许作为 GI/emissive source；
- 当前 profile 的质量上限。

系统自动显示：

- 当前 direct/shadow/GI/reflection provider；
- 预计 CPU/GPU/VRAM/page/sample 成本；
- 该灯对当前 view 的影响范围；
- 被拒绝、延迟或降级的原因；
- 历史接受率、shadow page miss、probe leak risk、SSR 命中率；
- 资源 revision、capture id、可复现 seed。

必须提供 debug view：

```text
light influence / tile-cluster occupancy / overflow
provider plan / budget heatmap / degradation chain
shadow page request-hit-miss-eviction / caster epoch
GI screen-world-probe-environment source
reflection source / roughness rate / confidence
history accept-reject / variance / clamp / disocclusion
unsupported source-material / resource rejection
```

## 16. 可维护性与扩展协议

### 16.1 新增灯型施工链

```text
author schema/import
→ canonical validation/units
→ handle/revision/delta
→ CPU sample/pdf/evaluate oracle
→ GPU payload/neutral/ABI test
→ exact/stochastic direct
→ shadow provider matrix
→ emitter/GI/reflection participation
→ budget/explain/debug
→ GPU/image/performance acceptance
```

任何一项缺失只能登记为 partial capability，不能把类型写进“已支持”列表。

### 16.2 新增 provider manifest

每个 provider 必须声明：

```text
target estimator / support / measure / PDF / bias
required/preferred capability / fallback
resource lifetime / sync / budget / residency
history identity / invalidation
deterministic seed behavior
oracle / golden / benchmark
known failure modes
```

### 16.3 禁止的完成方式

生产路径中禁止：

- `TODO`、`stub`、`placeholder` 代替真实执行；
- 没有 reason 的静默 fallback；
- null backend 结果冒充真实 GPU；
- buffer 非空冒充 HDR 输出正确；
- shader 编译成功冒充 scene-to-present 完成；
- CPU oracle 通过冒充 GPU/图像/性能通过；
- 旧 registry 和新 registry 双写并长期并存；
- 通过关闭灯、阴影、GI 或有效贡献来伪造性能达标。

大型 GPU 文件按 domain/pass 拆分；物理公式只保留一个 reference 实现，GPU 优化实现必须对拍。

## 17. 破坏性迁移方案

### 17.1 删除目标

最终删除：

- Bevy Light component 作为 Prism runtime lighting authority 的入口；
- render-scene/render-app 的双重 Light registry 和双写；
- 每帧 dense rebuild 作为默认上传路径；
- 没有 generation/revision/device proof 的异步缓存；
- provider 私自提交 GPU work 或写全局 buffer 的路径；
- unsupported source 导致同帧有效灯全部清空的错误处理；
- world/BVH miss 默认黑色；
- 常量 triangle radiance 作为生产材质/GI 路径；
- 只为兼容旧 API 而保留的 `LightPlugin`、旧 extraction、旧 probe/area registry。

### 17.2 允许保留的临时适配器

只允许单向：

```text
legacy ECS/component/import
        ↓
LegacyAdapter
        ↓
CanonicalLightingScene
```

禁止 canonical 回写 legacy owner，禁止新旧系统互相监听形成环。适配器必须有 owner、删除条件、迁移统计和截止 milestone。

### 17.3 迁移顺序

1. 固化 canonical scene、journal、identity、revision、snapshot；
2. 将旧 Bevy light 只读转换为 canonical mutation；
3. 完成 Directional/Point/Spot 的 direct scene-to-present；
4. 完成一个 shadow provider 的完整 vertical slice；
5. 完成 Rect/Disk/Capsule direct + visibility；
6. 完成 EnvironmentScene + MaterialScene + RadianceQuery；
7. 完成 GI/reflection fallback 链和 HDR image readback；
8. 删除旧 extraction、registry、plugin、双写测试和无主 fallback；
9. 将 `prism_render_scene` 的 Bevy 依赖收敛为明确的资源/mesh/ECS 适配边界；
10. 最终默认 profile 不再安装 Bevy Light/PBR authority。

## 18. 里程碑和退出门

| 阶段 | 交付 | 退出门 |
|---|---|---|
| M0 Contract | canonical domains、单位、identity/revision、ABI、PlanDecision、BudgetLedger、capture schema | 数学、ABI、序列化、invalid input、unsupported reason、replay schema 通过 |
| M1 GPU Scene | stable table、dirty range、neutral retirement、submission proof、device recovery | slot reuse/ABA、stale proof、skipped submit、partial failure、恢复注入通过 |
| M2 Direct | Directional/Point/Spot direct、HDR composition、present/EXR | 真实 GPU intermediate、HDR readback、混合有效/无效灯、CPU/GPU parity 通过 |
| M3 Shadow | 一个端到端 shadow provider、caster epoch、allocation identity、fallback telemetry | 相机/caster 移动、pool exhaustion、缺页、恢复、bias/噪声通过 |
| M4 Area | Rect/Disk/Capsule sample/pdf/evaluate、逐样本 visibility、planner 接线 | 近场、遮挡、动态 source、高 overlap、软影图像误差通过 |
| M5 Radiance | MaterialScene、RadianceQuery、Emitter、Environment miss | 动态材质、纹理、实例复用、AS reorder、unsupported material、environment transition 通过 |
| M6 GI/Reflection | screen/world/probe/env 与 SSR/world/probe/env coverage | 离屏遮挡、disocclusion、roughness 阶梯、漏光、历史、重复注能通过 |
| M7 Product | inspector、profile、Explain、DebugView、capture/replay、导入迁移 | 常见作者问题可定位；目标场景 P50/P95/P99 可复现 |
| M8 High-end | ReSTIR、HWRT、advanced cache、volume/offline provider | 每个 provider 独立 go/no-go；不以“代码已接入”作为退出 |
| M9 Cleanup | 删除 Bevy authority、旧 registry、双写和 placeholder 路径 | 静态扫描、依赖图、默认 profile、全量 contract/image/perf gate 通过 |

## 19. 验收矩阵

### 19.1 场景集

| 场景 | 必验内容 |
|---|---|
| S1 室内 Point/Spot | 单位、衰减、cone、IES、局部 shadow、动态遮挡 |
| S2 户外 Directional/Sky | 大范围 shadow、environment、曝光、无重复注能 |
| S3 8→4096 灯 | overlap、overflow、exact/stochastic、VRAM、斜率 |
| S4 Rect/Disk/Capsule | sample/pdf、source extent、visibility、近场软影 |
| S5 Emissive-heavy | distribution update、材质纹理、visibility、reservoir identity |
| S6 动态几何/材质 | hit identity、AS reorder、history reject、非黑 miss |
| S7 镜面 roughness 阶梯 | SSR/world/probe 切换、接缝、denoise、parallax |
| S8 探针/缓存 | brick residency、leak risk、scenario、stale rejection |
| S9 大世界流送 | cell load/unload、page/brick/AS residency、lineage |
| S10 失败注入 | OOM、pool full、unsupported、device lost、stale proof |
| S11 透明/薄几何 | 明确支持范围、fallback、无伪完成 |
| S12 确定性 | fixed seed、排序、CPU/GPU 容差、跨帧稳定 |

### 19.2 测试层级

```text
数学单测
→ 数据契约
→ CPU oracle
→ GPU intermediate
→ HDR image
→ failure injection
→ performance P50/P95/P99
→ editor UX / Explain
```

任何层级缺失都只能标记 partial；不能用下层通过替代上层通过。

## 20. 当前仓库的真实边界（截至 2026-10-20）

以下是基于当前工作树和已有文档的边界判断，不是完成声明：

### 已有基础

- `prism_render_app` 已有 native lighting scene、GPU lighting 表、上传/事务相关代码和 presentation 相关代码；
- `prism_render_architecture` 已有 lighting contract、recipe/trace/cache/replay、reference 和多种 lighting provider 资产；
- `prism_render_scene` 已有 lighting/cluster、area light、IBL、shadow、virtual shadow、world ReSTIR 等模块；
- Directional、Point、Spot、Rect、Disk、Capsule 已有不同程度的 canonical payload、增量上传或面积光测试基础；
- shadow provider 已有 cascades、point cube、spot projected shadow、atlas admission、depth draw、结构化 rejection 和 VSM 诊断基础；
- Bevy Light 已不应继续作为 Prism lighting authority，缺少 canonical scene 时不能隐式创建 authority。

### 仍不能宣称完成

- canonical scene → planner → direct/shadow/GI/reflection → HDR composition → exposure/output → present/EXR 的完整闭环尚未由稳定真实 GPU HDR evidence 证明；
- EnvironmentScene、emissive distribution、完整 hit-time RadianceQuery 和 world miss fallback 仍需闭环；
- Rect/Disk/Capsule 尚不能因为 CPU oracle、固定样本或 ABI parity 就宣称完成生产逐样本 shadow visibility、many-light、GI participation 和图像验收；
- VSM 仍需跨帧稳定 slot allocator、完整 dynamic caster epoch producer、全灯型 provider 矩阵和真实 page residency 证据；
- Spot projected shadow 不能称为 Spot VSM；单一受限垂直切片不能称为完整 VSM 产品；
- `prism_render_scene` 仍保留 Bevy ECS、RenderApp/RenderGraph/RenderQueue、Bevy PBR/StandardMaterial 等适配依赖；删除 Bevy Light authority 不等于已经完成全仓 Prism runtime 迁移；
- 全局仍需清理实际生产路径中的 `TODO`、`stub`、`placeholder` 和静默 fallback；测试 label 不应被误判为生产实现，但也应在最终扫描中分类处理；
- 当前工作树存在大量其他模块改动，未审查的并行 agent 改动不能自动视为已经通过本方案验收。

## 21. 最终架构决策

1. Prism Light System = `CanonicalLightingScene + GPU Scene + Planner + Provider + HDR Composition + Evidence`，不是一个单独插件。
2. Light、Emitter、Environment、Geometry、Material、View 各自拥有权威数据，但通过统一 identity/revision/capability/budget/explain 协作。
3. Exact、stochastic、shadow map、virtual page、ray、screen、probe、environment 都是 provider；作者 API 不暴露内部算法名作为物理语义。
4. `RadianceQuery`、稳定身份、事务 proof、BudgetLedger、PlanDecision 和 Explain 是 GI/反射/虚拟阴影的前置条件。
5. 任何 miss、unsupported、budget rejection 都必须有非黑、单调、可解释的 fallback 或明确拒绝；不得静默制造结果。
6. 任何 AAA、顶级、实时、高性能结论都必须绑定硬件、内容、分辨率、profile、seed 和 P50/P95/P99 证据。
7. 允许破坏性更新：删除旧 Light API、旧 registry、双写、Bevy authority 和没有 owner 的兼容层。
8. 只有完成 source audit、contract test、HDR image evidence、GPU/perf evidence 后，才允许更新文档中的完成状态。

## 附录 A：核心接口示意

```rust
trait LightingScene {
    fn mutate(&mut self, command: LightingCommand) -> Result<SceneDelta, LightingError>;
    fn snapshot(&self) -> CanonicalLightingSnapshot;
}

trait RadianceQuery {
    fn query(&self, hit: SurfaceHit) -> Result<SurfaceRadiance, QueryError>;
}

trait LightingProvider {
    fn plan(&self, ctx: &LightingPlanContext) -> PlanDecision<ProviderPlan>;
    fn execute(&self, plan: &ProviderPlan, frame: &mut FrameExecution) -> ExecutionReceipt;
}

trait ShadowProvider {
    fn plan(&self, request: ShadowRequest, ctx: &ViewContext)
        -> PlanDecision<ShadowPlan>;
}

trait EvidenceSink {
    fn record(&mut self, receipt: FrameReceipt);
    fn capture(&mut self, request: CaptureRequest) -> Result<CaptureId, CaptureError>;
}
```

接口名称可变；不可变的是 ownership、identity、revision、budget、fallback、diagnostic、submission proof 和 replay 规则。

## 附录 B：参考资料

- Epic Games，Lumen Technical Details：<https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine>
- Epic Games，Shadowing in Unreal Engine：<https://dev.epicgames.com/documentation/en-us/unreal-engine/shadowing-in-unreal-engine>
- Epic Games，Hardware Ray Tracing in Unreal Engine：<https://dev.epicgames.com/documentation/en-us/unreal-engine/hardware-ray-tracing-in-unreal-engine>
- Unity，Adaptive Probe Volumes：<https://docs.unity3d.com/6000.0/Documentation/Manual/urp/probevolumes-concept.html>
- NVIDIA RTXDI SDK：<https://github.com/NVIDIA-RTX/RTXDI>
- Bitterli et al.，*Spatiotemporal reservoir resampling for real-time ray tracing with dynamic direct lighting*，SIGGRAPH 2020。
- Ouyang et al.，*ReSTIR GI: Path Resampling for Real-Time Path Tracing*，HPG 2021。

这些资料用于提炼分层表示、虚拟化资源、自适应 probe、时空重采样和能力建模等结构性经验；不构成 Prism 已达到相应产品成熟度、画质或性能的声明。
