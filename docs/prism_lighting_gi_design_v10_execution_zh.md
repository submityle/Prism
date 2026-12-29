# Prism 原生 Light / Shadow / GI / Reflection 执行版设计 v10

> 日期：2026-10-20  
> 继承：`docs/prism_lighting_gi_design_v9_aaa_zh.md`  
> 适用范围：Prism 通用实时 3D 渲染器  
> 文档性质：可实现、可验证、允许破坏性更新的执行设计；不是功能完成声明。

## 0. 一句话结论

Prism 现在已经具备原生 Light Scene、稳定句柄、增量 GPU 表、部分面积光 direct estimator、GI/SSR/VSM 等若干基础模块，但还没有形成完整的生产级照明产品闭环。

本版的目标不是继续堆叠“灯光、阴影、GI、反射”目录，而是把它们收束成一条唯一、可追踪、可降级、可回放的数据流：

```text
作者输入 / 导入 / 运行时命令
        ↓
Canonical Lighting Scene
  Light / Emitter / Environment / Geometry / Material
        ↓  validate + normalize + journal + revision
Immutable Scene Snapshot + SceneDelta
        ↓
GPU Scene Reconcile
  stable tables / distributions / acceleration / residency
        ↓
Per-view Planner
  capability + quality + budget + history + importance
        ↓
Lighting Work Graph
  direct → visibility/shadow → diffuse GI → reflection → reconstruction
        ↓
Scene-linear HDR Composition
        ↓
exposure → display transform → present / EXR / capture
        ↓
Receipt + Explain + Telemetry + Replay
```

任何模块如果不能接入这条链，就只能作为实验 provider，不能被称为 Prism 的生产照明系统。

当前代码边界（2026-10-20）：`pkg/prism_render_architecture/src/lighting/recipe_backend.rs` 仅注册 `DirectStochasticRt` 与 `DirectStochasticVsm` 两个可执行 architecture-side CPU provider，并为二者提供 deterministic twin；它们尚未接入 `prism_render_app` 的真实 GPU graph。`SpecializedDeterministic`、`WorldRestir` 以及其他 Shadow/GI/Reflection/Offline recipe 没有注册 backend，planner 会返回结构化 `Rejection::Unavailable(recipe)`，不会用 deterministic twin、candidate source、CPU reference 或 null graph 冒充执行路径。本文后续的完整生产闭环仍是目标设计，不是已完成声明。

## 1. v9 到 v10 的核心升级

| 主题 | v9 已有方向 | v10 执行化升级 |
|---|---|---|
| 场景权威 | Light/Emitter/Environment/Radiance 分域 | 明确五层生命周期、唯一写入口和变更传播图 |
| 算法选择 | exact/stochastic、map/VSM/ray、screen/probe/world | 统一 `PlanDecision`、预算账本、能力图和最小驻留时间 |
| 灯光 | stable table 与部分 area direct | 所有灯型必须完成 `author → canonical → GPU → shading → present` 证明 |
| 阴影 | provider、虚拟页、fallback | caster epoch、页请求、深度绘制和 visibility record 使用同一 allocation 身份 |
| GI | screen/probe/world 分层 | 明确 support、PDF、偏差、失效和 miss radiance，禁止黑色伪回退 |
| 反射 | SSR/world/probe/environment 回退链 | 将 roughness、置信度、历史和 provider 切换纳入同一 view plan |
| 性能 | P50/P95/P99 原则 | 每个 pass 必须提交预算账本，超预算在执行前拒绝或降级 |
| 易用性 | 强类型单位、profile、Explain | 面向作者只暴露意图；将 provider、成本和降级原因可视化 |
| 维护性 | ABI、oracle、capture 原则 | 以 contract test、golden frame、failure injection 作为发布门槛 |
| 迁移 | 删除旧 Bevy Light 权威 | 用一次性导入适配器迁移，迁移后删除旧 registry 和双写路径 |

## 2. 设计目标与硬边界

### 2.1 必须达到的产品性质

- 支持 Directional、Point、Spot、Rect、Disk、Capsule/Line、Environment、Emissive Mesh 八类发光语义。
- 作者输入使用显式单位、色彩空间和贡献域；GPU payload 不承载含义不明的裸 `f32`。
- 同一个 canonical scene 能被实时、编辑器预览、离屏 capture、低端 fallback 和未来 reference renderer 消费。
- 直接光、阴影、GI、反射、体积和透明路径共享 identity、材质查询、预算和诊断，但不共享错误的估计器或 history。
- 一个无效灯、一个不支持材质或一个失效 provider 只能局部失败，不能清空同帧其他有效贡献。
- 质量降低时只减少样本、范围、更新频率、分辨率或模型精度，不得凭空增加能量、制造黑洞或改变作者单位含义。
- 所有高级功能都必须能回答：使用了哪个 provider、成本是多少、为什么降级、依赖哪些 revision、何时失效。

### 2.2 首个生产闭环不强行承诺

- 完整 Nanite 等价虚拟几何。
- 所有透明、毛发、云、水和体积天气的统一高质量 GI。
- 跨厂商一致的硬件 RT 性能。
- 电影级离线路径追踪器和机器学习降噪器。
- 任意场景、任意 GPU、任意分辨率下固定的“AAA 帧时间”。

这些能力可以作为 provider 或后续 profile，但不应成为基础 Light API 的隐含前提。

## 3. 借鉴顶级产品，但不复制产品边界

### 3.1 Unreal Engine：分层覆盖与虚拟化阴影

Lumen 的重要启示是：屏幕空间、世界表示和硬件/软件追迹可以组成分层覆盖，而不是要求单一算法覆盖全部情况。Virtual Shadow Maps 的重要启示是：高分辨率阴影必须和虚拟地址、按需页、缓存、几何剔除以及性能开关一起设计。

Prism 采用这些结构性经验，但不把 Lumen Scene、Distance Field、VSM page 或某个 UE 组件名变成上层语义。Prism 的上层只表达光源、辐射、可见性、质量和预算；具体 representation 由 provider 选择。

### 3.2 Unity：自适应 probe、brick 和 streaming

Adaptive Probe Volumes 说明了低频间接光不应使用全世界固定均匀网格：几何复杂、室内、门户和光照边界需要更高密度，空旷区域则需要更低密度和流送。Prism 将 brick level、validity、sky occlusion、scenario 和 residency 作为显式数据，而不是将 probe 当作不可解释的全局 ambient 值。

### 3.3 NVIDIA ReSTIR / RTXDI：采样库不是场景权威

ReSTIR/RTXDI 证明了 many-light 和间接光可以通过候选、proposal、reservoir、时空复用降低对光源总数的敏感度。但它们仍然需要应用层提供材质、可见性、PDF、场景变化和历史身份。Prism 将 ReSTIR 作为 direct/GI provider，不允许它直接拥有 LightScene、MaterialScene 或 GPU 生命周期。

### 3.4 AMD/跨厂商时域重建：信号专治

阴影、镜面反射、漫反射 GI 的噪声频率、几何边缘和历史失效原因不同。Prism 不采用万能 history 或万能 blur；每个 signal 拥有自己的 `HistoryKey`、accept/reject、variance、clamp 和质量预算。

### 3.5 Prism 的最终取舍

| 问题 | Prism 方案 |
|---|---|
| 大量局部灯 | exact clustered + stochastic many-light 双路径，由 planner 选择 |
| 大世界阴影 | conventional、virtual pages、ray visibility、contact refinement provider |
| 低频 GI | adaptive brick/probe/cache + screen/world coverage |
| 高质量反射 | SSR/SSSR + world trace + local/global environment |
| 内容变化 | stable identity + revision + dirty range + 局部失效 |
| 平台差异 | CapabilityGraph + profile recipe，不用编译宏假装支持 |
| 质量变化 | BudgetLedger + hysteresis + minimum residency |

## 4. 五层架构与唯一所有权

照明系统固定拆成五层。层与层之间只能通过 contract 传递，不允许 provider 私下复制第二份权威状态。

### 4.1 Semantic Layer

职责：作者意图、单位、形状、颜色、mobility、贡献开关、linking、优先级和迁移信息。

所有权：canonical scene owner。

禁止：写 GPU buffer、直接提交 pass、读取 Bevy Light 作为最终值。

### 4.2 Representation Layer

职责：geometry/material/environment/emitter 的可查询表示，包括 mesh、BVH/AS、probe brick、emissive distribution、environment map 和 residency。

所有权：各资源域 owner；RadianceQuery 只提供查询，不成为第二份材质真值。

禁止：在 representation 内偷偷改变作者单位或绕过 canonical revision。

### 4.3 Planning Layer

职责：按 view、device、quality、budget、history 和 importance 选择 recipe/provider，生成不可变 `FrameLightingPlan`。

所有权：planner。

禁止：Execute 阶段临时切换 provider、扩大预算或隐式修改 canonical scene。

### 4.4 Execution Layer

职责：reconcile GPU resources、record/dispatch/render、submit、acknowledge 和 retire。

所有权：render app / RHI integration。

禁止：定义物理意义、创建作者级灯光对象、静默吞掉 submission failure。

### 4.5 Evidence Layer

职责：receipt、telemetry、debug view、capture、replay、golden image、oracle 和 benchmark。

所有权：debug/benchmark infrastructure。

禁止：为了通过指标修改实际执行结果，或把 null backend 结果伪装成真实 GPU 结果。

## 5. Canonical Scene 与事件传播

### 5.1 四个权威域

```text
LightScene        analytic / extended lights
EmitterScene      emissive mesh / primitive / triangle distribution
EnvironmentScene  sky / atmosphere / environment radiance / miss source
RadianceScene     geometry hit → material/texture/emission/BSDF query
```

四个域共享 `SceneIdentity`、revision、budget、capability 和 explain 协议，但不共用未经定义的衰减、PDF 或 visibility 公式。

### 5.2 变更传播图

```text
AuthorCommand
  → Validate/Normalize
  → CanonicalMutation
  → SceneDelta + JournalEntry
  → DomainRevision
  → AffectedRange / AffectedCells / AffectedHistory
  → GPU Reconcile + Planner Invalidation
  → FrameLightingPlan
```

每一个 delta 必须回答：

- 哪个 domain、哪个 handle、哪个 revision 变化？
- 影响哪些 GPU table 或 distribution segment？
- 影响哪些 view、shadow page、probe brick、reservoir 或 history？
- 可以局部更新，还是必须 epoch 失效？
- 如果更新失败，pending frontier 如何保留？

### 5.3 稳定身份

```text
SceneIdentity { lineage, sequence, epoch }
StableHandle  { table, slot, generation }
ResourceKey   { handle, content_revision, device_generation }
HistoryKey    { signal, surface, material, light/env epoch, view, extent, pattern }
```

slot 复用前必须先写 neutral payload，并等待对应 queue 的 completion proof。旧 handle、旧异步结果、旧 shadow page、旧 reservoir 和旧 history 必须拒绝。

## 6. 灯光语义与作者 API

### 6.1 对作者暴露意图，对系统保留物理量

示意 API：

```rust
let key = lighting.add(
    Light::spot()
        .intensity_candela(1_500.0)
        .outer_angle_degrees(25.0)
        .ies(profile)
        .shadow(ShadowRequest::Auto)
        .contributes(Contribution::DIRECT | Contribution::SPECULAR),
)?;
```

规则：

- 单位进入方法名或强类型；禁止 `intensity: f32` 承担 Nits、Lumens、Candela、Lux 多种含义。
- 色温、色域、IES、source extent、light function 和贡献域必须可独立修改并产生独立 revision。
- `Auto` 只表示 planner 选择 provider，不代表没有可解释结果。
- 非 finite、负值、非法 cone、错误 basis、无效 emitter identity 在 canonical 层拒绝。
- 编辑器可对输入做可恢复 clamp，但必须生成 warning；runtime/cook 可配置为 hard error。

### 6.2 灯型契约

| 灯型 | 关键语义 | 首选 direct | 首选 visibility | 生产前置 |
|---|---|---|---|---|
| Directional | lux、角直径、方向 | clustered exact | clipmap/VSM/ray | 远景稳定、级联/页失效 |
| Point | candela、范围、source radius | clustered exact | cube/octa/map/ray | 六面/接缝/软影 |
| Spot | candela、内外锥、IES | clustered exact | perspective map/VSM/ray | cone 边界、IES 采样 |
| Rect | nits/lumens、basis、面积 | area exact/stochastic | multi-sample/ray | sample/pdf/visibility |
| Disk | nits/lumens、半径 | area exact/stochastic | multi-sample/ray | solid-angle PDF |
| Capsule | nits/lumens、端点、半径 | analytic/sample | ray/contact | 近场形状误差 |
| Environment | sky/map/atmosphere | directional distribution | sky occlusion | miss radiance 唯一权威 |
| Emissive Mesh | 材质 emission、面积分布 | emitter sampling | sampled/ray | material query、distribution |

Rect/Disk/Capsule 的四样本 estimator 只能称为低成本 deterministic estimator；在逐样本 visibility、CPU oracle、reference 对比和高 overlap benchmark 通过前，不得宣称为生产级面积软阴影或完整 many-light。

## 7. GPU Scene、事务和设备恢复

### 7.1 分表而不是万能 LightTable

至少分为：

```text
DirectionalTable
PunctualTable
AreaTable
EmitterTable
EnvironmentTable
ShadowSourceTable
```

分表让 payload、访问模式和 ABI 更紧凑；跨表事务由同一个 `LightingUploadPlan` 统一确认，不能因为某张表校验失败而静默确认其他表。

### 7.2 上传事务

```text
read canonical frontier
→ reconcile dirty ranges
→ freeze immutable UploadPlan
→ stage/write
→ record GPU work
→ submit
→ SubmissionReceipt
→ acknowledge exact plan
→ completion/retirement
```

必须满足：

- 旧 plan 不能确认新 revision；
- skipped frame、surface acquire failure、pre-submit error 不推进 acknowledged frontier；
- present failure 与 GPU submission 成功分开记录；
- compaction 生成 remap 或 epoch invalidation，不能静默改 handle；
- device recovery 增加 `device_generation`，所有旧 GPU 资源和 history hard reset，从 canonical snapshot 重建。

### 7.3 ABI 规则

- Rust/IDL 是唯一 ABI 源；WGSL/HLSL/其他 shader 声明生成或校验得到。
- CI 检查 size、alignment、offset、stride、layout hash、neutral payload 和版本。
- 每个 shape payload 明确 kind、flags、source identity 和 revision，禁止通过零值或魔法数字猜测含义。

## 8. Unified Planner：能力、质量和预算

### 8.1 CapabilityGraph

能力至少包括：backend/API、shader model、storage/texture limits、subgroup、atomics、indirect dispatch、bindless、ray query/AS、timestamp、async queue 实际并发、格式支持和 residency。

provider 声明：

```text
required capabilities
preferred capabilities
fallback providers
resource limits
determinism behavior
known bias / unsupported cases
```

### 8.2 BudgetLedger

每个 view 的账本拆为：

```text
direct / shadow / diffuse_gi / reflection / volume
reconstruction / streaming / cache / reserve
```

每个 pass 申报：

```text
estimated_cpu_us / gpu_us
transient_bytes / persistent_bytes / upload_bytes
samples / rays / candidates / pages
quality_gain / known_bias / fallback
synchronization / async_eligibility
```

超预算的处理顺序：

1. 跳过无影响 tile/cluster；
2. 降低远处或低重要性更新频率；
3. 降低 samples/rays/pages 或内部 resolution；
4. 切到 cheaper provider；
5. 局部拒绝并返回环境/低频 fallback；
6. 只有在项目 policy 明确要求时才整帧失败。

### 8.3 PlanDecision

```rust
enum PlanDecision<T> {
    Selected(T),
    Degraded { from: T, to: T, reason: Reason },
    Deferred { until: FrameId, reason: Reason },
    Rejected { reason: Reason },
}
```

reason 必须是稳定枚举，例如：

```text
MissingCapability
TransientBudgetExceeded
ShadowPoolExhausted
HistoryInvalid
MaterialUnsupported
SourceDistributionStale
DeviceGenerationMismatch
PageRequestOverflow
```

recipe 切换加入 hysteresis、变化速率限制和最小驻留时间，避免 exact/stochastic、SSR/world、VSM/map 每帧抖动。

## 9. Direct Lighting 与 many-light

### 9.1 Exact clustered path

适合低到中等 overlap、确定性和没有高级 RT 能力的 profile：

```text
view culling
→ tile/cluster light list
→ kind/material bins
→ direct evaluate
→ shadow visibility
→ contribution mask
```

overflow 不得静默截断。可扩大临时池、分批执行、转 stochastic 或拒绝低优先级贡献，并将结果挂到 view explain。

### 9.2 Stochastic path

适合高 overlap、大量 area/emissive source：

```text
source distribution / light tree
→ candidates
→ proposal PDF
→ target evaluation
→ temporal/spatial reuse
→ visibility
→ radiance + moments + confidence
```

reservoir 至少携带 source kind、slot、generation、source revision、measure、proposal PDF、target、weight sum、candidate count、surface identity、view identity、sample pattern、visibility revision、age 和 confidence。

离散 PMF、面积测度和 solid-angle PDF 必须明确转换；没有 PDF、normalization 和 bias 记录的随机路径只能作为实验，不得进入默认 profile。

## 10. Shadow Provider 系统

### 10.1 provider 生命周期

```text
ShadowRequest
→ provider capability check
→ receiver demand
→ page/allocation plan
→ caster epoch validation
→ depth render
→ visibility binding
→ reconstruct/filter
→ receipt + telemetry
```

depth draw、page table entry、GPU shadow record 必须引用同一个 `ShadowAllocationId`，禁止出现“深度画在 A 页、shader 查 B 页”的索引错配。

### 10.2 virtual shadow page identity

```text
light_generation
+ projection_revision
+ caster_cell_revision
+ virtual_page_coordinate
+ quality_revision
+ device_generation
```

page allocator 必须具备 receiver-driven demand、确定性 priority、physical pool、pin/evict、static cache、dynamic overlay、coarse fallback、missing-page policy、dirty caster tracking 和结构化诊断。

动态 caster 移动必须推进 caster epoch；仅修改 transform 而不使相关页失效属于 correctness bug，不是性能优化。

### 10.3 按灯型选择

| 灯型 | 高质量 | 中质量 | 保底 |
|---|---|---|---|
| Directional | virtual clipmap / ray | cascaded/virtual reduced | conventional cascade |
| Spot | virtual perspective / ray | cached map | conventional map |
| Point | octa/cube virtual / ray | cached cube | conventional cube |
| Area | multi-sample ray | proxy/map filter | hard/contact approximation |
| Emissive | sampled ray | cache/probe | no direct visibility + explicit explain |
| Environment | sky occlusion/world visibility | probe occlusion | environment radiance only |

任何 provider 都必须明确 source size/angle 是否真正影响 visibility；传统 shadow map 不能伪称为真实面积软影。

## 11. RadianceQuery、Emitter 与材质真值

### 11.1 命中身份

```text
primitive_id
+ instance_generation
+ geometry_revision
+ material_id
+ material_revision
+ barycentric/local coordinate
```

软件 BVH、硬件 AS、SDF 或其他 representation 只返回命中，不拥有材质真值。命中后必须通过 `RadianceQuery` 获取：

- geometric/shading normal、tangent、UV；
- base color、roughness、metalness、IOR、transmission、opacity；
- emission 及其纹理/颜色空间；
- BSDF/material closure 或受控 Material IR；
- surface flags、two-sided、alpha、light-linking；
- support level 和 fallback reason。

常量 triangle radiance 只能作为 CPU/GPU 骨架测试，不能作为生产 emissive 或 GI 的材质实现。

### 11.2 Emissive distribution

distribution 以 area × luminance 为基础，可按空间、方向、材质重要性分层。纹理、材质、实例 transform 变化只更新受影响 leaf/segment。

必须能从同一输入重算 proposal PDF、solid-angle PDF、visibility 和最终权重；同一 emission 不得同时作为材质命中贡献和独立点光被重复注能。

## 12. GI 系统

### 12.1 三层 coverage

```text
screen hit with valid material
    → screen result
screen miss / invalid
    → world trace
world miss / unsupported / over budget
    → adaptive probe/cache
probe miss / invalid
    → EnvironmentScene miss radiance
```

这是单调 fallback，不是无约束线性混合。多个 estimator 共同贡献时，必须定义共同 target、support、PDF、MIS/resampling normalization 和 bias。

### 12.2 Adaptive Probe/Cache

- 使用 adaptive brick，按几何密度、室内/门户、光照变化和 streaming budget 调整 level。
- 保存 validity、relocation、classification、sky occlusion、leak risk、scenario 和 confidence。
- brick residency、update queue、dirty region、cache hit、leak correction 和 stale read 必须可观察。
- cache key 至少包含位置 cell、normal cone、material class、scene/light/environment revision、device generation。

### 12.3 生产进入条件

生产 GI 前置：

1. hit-time RadianceQuery 完整；
2. world miss 到 EnvironmentScene；
3. 固定样本 CPU oracle 与 GPU intermediate 对拍；
4. disocclusion、dynamic geometry、material change、cache stale rejection 测试通过；
5. 与 reference path 完成固定样本和固定时间误差报告；
6. 低预算 profile 仍能提供非黑、能量受控且可解释的结果。

## 13. Reflection 系统

```text
explicit planar override
→ SSR/SSSR valid hit
→ world-space reflection trace
→ local probe with parallax correction
→ global EnvironmentScene
```

roughness 同时决定 ray/cone、mip、sample rate、provider 和 denoiser，不得只在最后做 blur。SSR 命中必须通过 depth/thickness、normal、material、edge 和 confidence 检查；miss 不得默认黑色。

diffuse GI 与 specular reflection 不共享 reservoir/history，但可以共享 source identity、geometry representation 和 RadianceQuery。

## 14. Temporal、重建与合成

### 14.1 HistoryKey

```text
signal_kind
+ surface_id / instance_generation
+ material_revision
+ light_or_environment_epoch
+ view_id / projection_revision
+ render_extent / render_scale
+ sample_pattern / algorithm_revision
```

camera cut、teleport、projection jump、device recovery 直接 hard reset。材质、光源、环境和局部几何变化按受影响范围 soft invalidate。每种 signal 记录 accept/reject、variance、clamp、disocclusion、ghosting proxy 和 response lag。

### 14.2 Scene-linear 合成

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

任何 lighting pass 不得私自 gamma、tone map 或重复曝光。HDR10、SDR 和 EXR 共享 scene-linear source，但使用不同 output transform。

## 15. 易用性、编辑器和诊断

### 15.1 作者工作流

作者只需要理解：

- 光源类型与单位；
- 影响范围与贡献域；
- 阴影意图和质量偏好；
- mobility/update policy；
- 是否允许作为 GI/emissive source。

系统自动显示：

- 当前 provider；
- 预计 GPU/显存/页/样本成本；
- 降级链与触发原因；
- 对当前 view 的实际影响范围；
- 历史有效率和 shadow/GI/reflection coverage。

### 15.2 必须提供的 debug view

- light influence、tile/cluster occupancy、overflow；
- selected provider、PlanDecision、budget heatmap；
- shadow page request/hit/miss/eviction、caster epoch；
- GI screen/world/probe source、trace miss、leak risk；
- reflection source、roughness rate、hit distance、confidence；
- history accept/reject、variance、clamp、disocclusion；
- unsupported source/material、fallback 和 rejection reason。

### 15.3 最小 capture/replay 包

```text
canonical scene snapshot hash
scene delta journal
capability/profile/budget
all domain revisions and device generation
FrameLightingPlan and provider decisions
resource sizes and upload ranges
random seeds and sample pattern
shader/package/layout hashes
selected intermediate readbacks
HDR output checksum / image diff metadata
```

## 16. 性能和内存：用预算管理，而不是口号

### 16.1 关键指标

每个场景和 profile 至少记录：

```text
CPU/GPU P50/P95/P99 and max
VRAM resident/peak
upload bytes and dirty ranges
light overlap and cluster overflow
shadow pages requested/resident/missed
GI rays/samples/probe hit rate
reflection hit rate and history acceptance
PSO miss, shader compile stall, queue wait
thermal/power state and frame hitch source
```

### 16.2 不允许的性能结论

- 不用“4096 灯”单独代表 many-light 能力；必须给出可见数、重叠、阴影比例、灯型、材质和分辨率。
- 不用单次平均帧时间代表稳定性能；必须提供 P50/P95/P99 和 hitch 原因。
- 不用关闭阴影、GI 或有效贡献换取“通过”。
- 不把 CPU oracle、shader compile、null backend 当作真实 GPU 产品证据。

### 16.3 内存池

```text
Light/Emitter pool
Shadow page pool
Probe/Cache pool
Trace/AS pool
History pool
Transient scratch pool
```

池耗尽必须在 Build 阶段产生 Degraded/Rejected 决策；禁止 Execute 阶段无界增长。

## 17. 可维护性与扩展协议

### 17.1 新增灯型必须通过的链路

```text
author schema/import
→ canonical validation/units
→ identity/revision/delta
→ CPU sample/pdf/evaluate oracle
→ GPU payload/neutral/ABI test
→ exact/stochastic direct
→ shadow provider matrix
→ emitter/GI/reflection participation
→ budget/explain/debug
→ GPU/image/performance acceptance
```

任何一项缺失只能标记为 partial capability。

### 17.2 新增 provider 必须声明

- target estimator、support、measure、PDF、bias；
- 输入输出和访问模式；
- required/preferred capability 与 fallback；
- resource lifetime、同步、预算和 residency；
- history identity/invalidation；
- deterministic seed 行为；
- oracle、golden、benchmark 和已知失败模式。

### 17.3 维护规则

- 一个物理公式只有一个 reference 实现，GPU 优化实现必须对拍。
- 旧 API 适配器必须有 owner、删除条件和截止 milestone。
- 禁止 `TODO`、`stub`、`placeholder` 和静默 fallback 作为生产实现。
- 大型 GPU 文件按 domain/pass 拆分，避免重新形成单体 `lighting_gpu.rs`。
- feature flag 只控制 provider/capability，不改变同一 API 的物理意义。

## 18. 破坏性迁移方案

### 18.1 删除目标

- 删除 Bevy Light component 作为 Prism runtime lighting authority 的入口。
- 删除 render-scene/render-app 双重 Light registry 和双写。
- 删除每帧 dense rebuild 作为默认上传路径。
- 删除没有 generation、revision、device proof 的异步缓存。
- 删除 provider 私自提交 GPU 工作或写全局 buffer 的路径。
- 删除 unsupported source 导致整帧有效灯清空的错误处理。
- 删除 BVH miss 默认黑色和常量 triangle radiance 的生产路径。

### 18.2 迁移顺序

1. 建立 canonical scene 和 import adapter。
2. 将旧 Bevy light 只读转换为 canonical mutation。
3. 完成 Directional/Point/Spot 的 scene-to-present 闭环。
4. 完成 shadow provider 的一个端到端切片。
5. 完成 Area direct + visibility。
6. 完成 EnvironmentScene + RadianceQuery。
7. 完成 GI/reflection fallback 链。
8. 删除旧 extraction、registry、plugin 和双写测试。

迁移适配器只允许 `legacy → canonical` 单向流动；canonical 永远不回写 legacy owner。每个阶段都必须有 source reference audit，确认旧入口没有生产调用者后再删除。

## 19. 实施里程碑与退出门

### M0：Contract / ABI / Evidence

交付：canonical domain、单位、identity/revision、ABI 校验、PlanDecision、CapabilityGraph、BudgetLedger、capture schema。

退出：数学、ABI、serialization、invalid input、unsupported reason 和 replay schema 测试通过。

### M1：Stable GPU Scene

交付：create/update/remove、dirty range、neutral retirement、submission/completion proof、device recovery、compact work list。

退出：slot reuse/ABA、stale proof、skipped submit、partial table failure、compaction 和设备恢复注入通过。

### M2：基础灯 scene-to-present

交付：Directional/Point/Spot exact direct、HDR compose、窗口/离屏一致、每灯 rejection。

退出：真实 GPU 中间 buffer、HDR readback、present receipt、混合有效/无效灯场景和 CPU/GPU parity 通过。

### M3：阴影垂直切片

交付：Directional + Spot 或 Point 中的一种 provider、dynamic caster epoch、page/map allocation、fallback telemetry。

退出：相机移动、caster 移动、pool exhaustion、missing page、device recovery、shadow bias/噪声和 allocation identity 测试通过。

当前状态：Directional cascades、Point cube、Spot projected shadow 的 provider 主体、atlas admission、depth draw、结构化 rejection，以及 VSM request/hit/miss/allocation/eviction/residency 诊断已经接入代码；仍不能视为 M3 退出，因为定向测试尚未通过，动态 caster epoch 的上游 producer 尚未形成，atlas 也尚未升级为跨帧稳定 slot allocator。

### M4：Area direct + visibility

交付：Rect/Disk/Capsule 的 sample/pdf/evaluate、逐样本 visibility、exact/reference 对比、planner 接线。

退出：source extent、遮挡、近场、动态 source、高 overlap 和软影图像误差通过。

当前状态：Rect/Disk/Capsule 的 CPU oracle、代表采样、GPU ABI、提取/缓冲路径和固定样本 parity 测试已补齐；同时修复了 Capsule GPU/CPU parity、退化轴、NaN/Inf、背面裁剪和累计结果有限值保护。仍不能视为 M4 退出，因为逐样本 shadow visibility、真实 GPU 图像误差、高 overlap 和 planner 生产接线尚未完成。

### M5：Emitter + Environment + RadianceQuery

交付：emissive distribution、材质/纹理命中、sky/environment miss、无重复注能。

退出：动态材质、纹理、实例复用、AS reorder、unsupported material、environment transition 通过。

### M6：GI + Reflection coverage

交付：screen/world/probe fallback、SSR/world/probe/environment fallback、signal-specific reconstruction。

退出：离屏遮挡、disocclusion、roughness 阶梯、漏光、历史响应、能量重复和非黑 miss 通过。

### M7：产品化

交付：编辑器 inspector、profile、Explain、DebugView、capture/replay、导入迁移、目标硬件矩阵。

退出：常见作者问题可由 Explain/DebugView 定位；目标场景 P50/P95/P99 可复现；旧 compatibility layer 删除。

### M8：高端 provider

候选：HWRT、ReSTIR DI/GI、advanced radiance cache、volumetric lighting、offline/reference integration。

进入条件：M0–M7 已稳定；每个 provider 通过独立 go/no-go benchmark，不以“算法已接入”作为退出依据。

## 20. 验收矩阵

| 场景 | 必验内容 |
|---|---|
| 室内 Point/Spot | 单位、衰减、cone、局部 shadow、动态遮挡 |
| 户外 Directional/Sky | 大范围 shadow、environment、曝光、无重复注能 |
| 8→4096 灯 | overlap、overflow、exact/stochastic、VRAM、斜率 |
| Rect/Disk/Capsule | sample/pdf、source extent、visibility、软影误差 |
| Emissive-heavy | distribution update、材质纹理、visibility、reservoir identity |
| 动态几何/材质 | hit identity、AS reorder、history reject |
| 离屏 GI | screen miss、world/probe/environment fallback、漏光 |
| 镜面 roughness 阶梯 | SSR/world/probe 切换、接缝、denoise |
| 大世界流送 | brick/page/AS residency、cell unload/load、lineage |
| 失败注入 | OOM、pool full、unsupported、device lost、stale proof |
| 透明/薄几何 | 明确支持范围、fallback、无伪完成 |
| 确定性 | fixed seed、排序、CPU/GPU 容差、跨帧稳定 |

测试层级固定为：数学单测 → 数据契约 → CPU oracle → GPU intermediate → HDR 图像 → 失败注入 → 性能 P50/P95/P99 → 编辑器 UX。

## 21. 当前仓库状态（截至 2026-10-20）

### 21.1 可确认的基础

- architecture 层已有 Light contract、recipe/plan、trace/cache/replay 和 reference 资产。
- stable table 已具备 slot/generation、neutral retirement、submission/completion proof、device generation/queue domain 和恢复重建语义。
- Rect/Disk/Capsule 已有 canonical conversion、Nits/Lumen 到 scene-linear radiance、stable area handle、capacity validation 和 4-sample direct estimator。
- app 侧已有 Directional/Point/Spot/Rect/Disk/Capsule 的部分 canonical payload、增量上传和三表事务接线。
- shadow provider 已覆盖 Directional cascades、Point cube、Spot projected shadow 的基础计划与执行路径，并提供 atlas admission、depth draw、结构化 rejection 及 VSM 页请求/命中/缺页/分配/驱逐/驻留诊断。
- lighting extraction 已停止在提取阶段隐式创建 canonical authority；缺失 canonical scene 时只使用临时空快照，统计数量由 canonical scene 派生；Bevy Light 仅保留为提取与 GPU/RHI 适配边界。
- Rect/Disk/Capsule 已具备 CPU oracle、固定样本、GPU ABI、提取与 buffer 接线；面积光 shader 对退化几何、非法有限性、背面和小半径 Capsule 有明确处理。

### 21.2 仍然不能宣称完成

- 真实 GPU adapter、HDR readback、面积光图像误差和完整 scene-to-present parity 尚未形成稳定证据。
- Rect/Disk/Capsule 尚未完成生产逐样本 shadow visibility、many-light、GI participation、planner 接线和真实 GPU 图像误差验收。
- EnvironmentScene、emissive distribution、完整 hit-time RadianceQuery、world miss fallback 仍需闭环。
- VSM/page residency、全灯型生产阴影、ReSTIR DI/GI、完整 SSR/probe 反射和硬件性能矩阵仍需验证。
- Shadow provider 的定向测试目前仍被工作树中 lighting/material/water/resolve 等范围外编译错误阻断；因此“代码已接入”不等于“测试已通过”。
- 面积光新增测试目前也无法获得全局 Cargo 绿色结果，最近阻断点为 `prism_render_architecture/src/particle/authoring.rs:893` 的 `ExposedParam` 缺少 `target` 字段；局部 diff-check 与 rustfmt 检查已通过。
- 当前 dynamic caster epoch 在缺少上游 caster-history producer 时必须返回结构化 `MissingDynamicCasterEpoch` rejection；不能把缺失 epoch 当作静态阴影继续使用。
- 当前 Spot 阴影路径是 classic projected shadow，不宣称为 Spot VSM；VSM 仍是单 primary directional 的受限垂直切片。
- `prism_render_scene` 仍保留 Bevy RenderApp、RenderGraph、RenderQueue、Bevy PBR/StandardMaterial 等底层集成；这意味着“删除 Bevy Light 权威”不等于“全仓删除 Bevy render”。
- 当前工作树存在大量与本方案无关的用户改动；本文件不把未审查的并行改动自动视为已完成能力。

## 22. 最终决策

1. Prism 的 Light system 不是单独的 `LightPlugin`，而是 canonical lighting scene + planner + provider + HDR composition + evidence 的产品域。
2. Bevy Light 可以作为短期输入适配器，不能继续作为 Prism runtime authority。
3. stable identity、revision、submission proof、RadianceQuery、BudgetLedger 和 Explain 是 GI/反射/虚拟阴影的前置条件。
4. Exact、stochastic、shadow map、virtual page、ray、screen、probe 和 world trace 都是 provider，不是作者 API。
5. 任何“AAA”“顶级”“实时”“高性能”结论必须绑定硬件、内容、分辨率、profile、seed 和 P50/P95/P99 证据。
6. 破坏性更新允许删除旧 API，但每一步必须先有迁移报告、契约测试和可回放证据。

## 附录 A：核心接口示意

```rust
trait LightSampler {
    fn sample(&self, ctx: &SampleContext, random: [f32; 4]) -> LightSample;
    fn pdf(&self, ctx: &SampleContext, sample: &LightSample) -> Pdf;
    fn evaluate(&self, ctx: &SampleContext, sample: &LightSample) -> Radiance;
}

trait RadianceQuery {
    fn query(&self, hit: SurfaceHit) -> Result<SurfaceRadiance, QueryError>;
}

trait ShadowProvider {
    fn plan(&self, request: ShadowRequest, ctx: &ViewContext)
        -> PlanDecision<ShadowPlan>;
}

trait LightingProvider {
    fn plan(&self, ctx: &LightingPlanContext) -> PlanDecision<ProviderPlan>;
    fn execute(&self, plan: &ProviderPlan, frame: &mut FrameExecution);
}
```

接口名称只是示意；真正不可变的是 ownership、identity、revision、budget、fallback、diagnostic 和 proof 规则。

## 附录 B：参考资料

- [Epic Games：Lumen Technical Details](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine)
- [Epic Games：Shadowing in Unreal Engine](https://dev.epicgames.com/documentation/unreal-engine/shadowing-in-unreal-engine?lang=en-US)
- [Epic Games：Hardware Ray Tracing in Unreal Engine](https://dev.epicgames.com/documentation/en-us/unreal-engine/hardware-ray-tracing-in-unreal-engine)
- [Unity：Adaptive Probe Volumes 概念](https://docs.unity3d.com/cn/6000.0/Manual/urp/probevolumes-concept.html)
- [NVIDIA RTXDI：SDK 与集成说明](https://github.com/NVIDIA-RTX/RTXDI)
- Bitterli et al., *Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting*, SIGGRAPH 2020.
- Ouyang et al., *ReSTIR GI: Path Resampling for Real-Time Path Tracing*, HPG 2021.

这些资料用于提炼分层表示、虚拟化资源、自适应 probe、时空重采样和平台能力建模等设计模式；它们不构成 Prism 已达到对应产品成熟度的声明。
