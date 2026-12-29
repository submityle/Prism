# Prism 次世代 AAA 光照系统 v15：Unified Radiance Fabric

> 版本：v15.0
> 日期：2026-10-21
> 状态：生产架构设计、破坏性升级合同和实施路线；不是整体完成声明。
> 目标平台：高端 PC / 主机级实时渲染；低端设备通过显式 profile 降档，不改变核心语义。
> 迁移策略：允许破坏性 API、ABI、资源布局和生产路径更新；不保留长期旧 Light API、旧 registry、Spine 白色管线或 Bevy lighting 兼容层。

## 0. 执行结论

Prism 现在缺的不是一个 `LightPlugin`，也不是再增加几个 GI 算法。真正缺的是一条可验证、可预算、可恢复、能把真实材质和真实视图写入最终 HDR 像素的照明生产链。

v15 将系统定义为 `Unified Radiance Fabric`：所有光照信号都进入统一的 scene-linear 辐射执行模型，Direct、Shadow、GI、Reflection、Environment、Emission 和 Output 共享身份、版本、预算、失效和证据，但各自保留独立 estimator、历史和 provider。

```text
Authoring / Import / Runtime Commands
        ↓ 单位校验、物理量归一化、journal
Canonical Scene
  Geometry | Surface | Light | Emitter | Environment | View
        ↓ stable identity、revision、delta
GPU Scene / Residency / Resource Transaction
        ↓ 每视图不可变计划
Radiance Plan
  visibility → direct → indirect → reflection → reconstruction
        ↓ 唯一合成 owner
Scene-linear HDR Color Target (Rgba16Float 或等价合法目标)
        ↓ exposure → display transform
Present / HDR Capture / EXR
        ↓ 证据、诊断、重放、benchmark
```

### 0.1 v15 的硬决策

1. `CanonicalScene` 是 CPU 语义唯一权威，GPU Scene 只负责资源化和提交生命周期。
2. `RadiancePlanner` 是每视图 provider 选择、质量、预算、历史和降级的唯一入口。
3. 所有 opaque surface 只能有一个最终 HDR color owner；中间 storage buffer 不能冒充最终画面。
4. Direct、Shadow、GI、Reflection 不共享未定义的采样估计量、历史纹理或错误 fallback。
5. 默认生产路径必须使用真实 position、normal、material、view、light binding；白色 mesh、identity camera、零光源不能作为完成替代。
6. 缺少必要资源时必须显式拒绝并报告原因；不能静默跳过、清零、读旧 generation 或返回未初始化结果。
7. 任何质量降级都必须是 planner 产生的可解释决定，并写入 frame plan 和 telemetry。
8. 生产 runtime 最终不得依赖 `bevy_*`；迁移期只允许单向输入 adapter。
9. “AAA”只表示某个明确的 `provider × profile × device × scene × resolution` 组合通过完整证据门，不表示所有设备和所有场景都免费获得最高质量。

### 0.2 v14 → v15 的主要升级

| 方面 | v14 | v15 |
| --- | --- | --- |
| 核心抽象 | Direct/Shadow/GI/Reflection 的生产合同 | 统一 Radiance Fabric 与信号生命周期 |
| 计划 | 每视图 provider planner | 每视图不可变 Radiance Plan + 预算账本 + 依赖图 |
| 采样 | provider 自己管理候选和历史 | 统一 candidate/visibility/history contract，估计器保持独立 |
| 材质 | forward-lit ABI 已定义 | Material IR、closure budget、AOV、输出 owner 全链路接通 |
| 资源 | GPU 表和事务 | frame-scoped binding snapshot、generation、recovery、residency 一体化 |
| 质量 | 规则化降级 | 按感知误差、尾延迟、显存和历史置信度联合决策 |
| 完成证据 | HDR target 和 provider 门 | 端到端像素、故障注入、重放、性能分位和删除门全部绑定 |

## 1. 产品目标与边界

### 1.1 必须达到的产品能力

- 真实方向光、点光、聚光、矩形/圆盘面积光和天空环境。
- 常规阴影、缓存阴影、虚拟页阴影和可选硬件光追 visibility provider。
- 屏幕空间细节、世界空间辐射缓存/探针、软件或硬件 trace 的分层 GI。
- SSR、环境反射、探针反射和可选 RT reflection 的置信度合成。
- PBR opaque 为首个生产基线，同时为透明、毛发、皮肤、水面、体积和 NPR 保留 closure 入口。
- 自动 LOD、动态分辨率、采样数、更新率、页池和 history 的联合质量控制。
- 编辑器可解释、可视化、可重放；运行时可监控、可恢复、可诊断。

### 1.2 首发基线

首发发布不要求所有高级 provider 同时启用，但必须完成一条不伪装的基础链：

```text
真实 mesh position/normal
→ 真实 material row
→ 真实 view/frame binding
→ direct light + conventional shadow
→ scene-linear HDR color attachment
→ exposure/display transform/present
```

在此基线闭环之前，GI、反射、virtual shadow、many-light 都只能作为未准入扩展，不能用于声明 AAA 完成。

### 1.3 非目标

- 不把编辑器、Cook、World Partition、网络同步、玩法规则和物理求解塞进光照核心。
- 不复制任何商业引擎实现、私有 shader 或受许可证约束的代码。
- 不承诺单一算法覆盖所有硬件、所有材质和所有分辨率。
- 不允许用“未来会接入”的接口数量代替真实像素、性能和恢复证据。

## 2. 参考优秀产品，但只借鉴结构

| 参考方向 | 借鉴原则 | Prism 的落地 |
| --- | --- | --- |
| UE 的 Lumen / Nanite / Virtual Shadow Map | 世界表示、按需页、屏幕与世界查询分层 | GeometryScene、SurfaceCache、ShadowPageProvider，均受 planner 和页预算控制 |
| Unity Adaptive Probe Volume | 空间自适应、probe brick、编辑器可视化 | RadianceBrick、scenario/revision/residency、边界和漏光诊断 |
| Frostbite/现代主机引擎 | clustered/forward+、稳定帧预算、材质与渲染解耦 | LightCluster、Material IR、固定 quality profile 和 P95/P99 证据 |
| NVIDIA RTXDI / ReSTIR 思路 | many-light 候选、时空重用、重要性采样 | CandidateSet 与 ReservoirProvider；不把 reservoir 当作场景权威 |
| 现代时域重建/降噪框架 | 每种信号独立 history、置信度和 disocclusion | Direct/GI/Reflection 分离 history schema，统一 invalidation key |
| RE Engine 等高端实时管线 | 硬件能力和内容类型驱动的多档质量 | CapabilityGraph + Profile + explain，不把高端路径硬编码为唯一路径 |

这些产品提供的是可验证的工程模式，不是 Prism 的 API、实现或许可证来源。所有实现必须重新建立 Rust/WGSL 的 ABI、参考结果和测试证据。

## 3. 总体架构：十个权威域

### 3.1 权威域

1. `GeometryScene`：mesh、instance、bounds、velocity、occlusion identity。
2. `SurfaceScene`：material IR、textures、normal、roughness、closure flags。
3. `LightScene`：analytic lights、environment、importance、mobility、shadow link。
4. `EmitterScene`：emissive surfaces、area distribution、sampling PDF、radiance。
5. `VisibilityScene`：depth、shadow maps、virtual pages、trace acceleration、visibility history。
6. `RadianceScene`：probe/brick/cache、scenario、irradiance、specular environment。
7. `ViewScene`：camera matrices、jitter、viewport、exposure、view family。
8. `PlanScene`：capability、quality、budget、provider、pass dependency、history decisions。
9. `OutputScene`：HDR target、AOV、display transform、capture、present。
10. `EvidenceScene`：frame plan、telemetry、replay input、readback、benchmark artifact。

每个域只有一个 owner。provider 可以读稳定快照和写声明的输出，但不能直接修改别的域的 canonical 数据或私有资源。

### 3.2 唯一数据流

```text
Command
  → Canonical mutation
  → SceneDelta
  → GPU reconcile
  → Capability/Quality/Budget planning
  → Candidate + Visibility preparation
  → Surface shading
  → Signal reconstruction
  → HDR composition
  → Display/present/capture
```

禁止从 shader 反向修改 canonical scene；禁止 provider 绕过 planner 自己创建长期 GPU 资源；禁止 presentation 重新解释 lighting 中已经完成的曝光或 gamma。

### 3.3 关键不变量

- 每个资源引用带 `handle + generation + revision`。
- 每个 provider 的输入输出带 `schema_digest` 和 `plan_revision`。
- 每个 history 都声明 producer、resolution、jitter、camera、scene 和 material invalidation key。
- 每个 GPU 提交都有 queue domain、device generation、resource revision 和 completion proof。
- 每个可选 pass 都有明确 `Enabled / Disabled / Rejected / Pending` 状态，不能只用空 buffer 表示失败。

## 4. Canonical 数据模型

### 4.1 作者 API 表达意图

作者只表达物理或艺术意图，planner 决定执行 provider：

```rust
Light::directional()
    .illuminance(Lux::new(80_000.0))
    .color(ColorLinear::white())
    .mobility(Mobility::Movable)
    .shadow(ShadowIntent::High);

Light::point()
    .intensity(Candela::new(800.0))
    .range(Meters::new(12.0));
```

所有输入在进入 canonical scene 时完成：单位校验、颜色空间转换、负值拒绝、范围归一化、稳定 identity、source revision 和变更 journal。

### 4.2 灯型合同

| 灯型 | Direct | Shadow | GI/Emitter | 首发策略 |
| --- | --- | --- | --- | --- |
| Directional | clustered/exact | CSM 或 virtual pages | environment 关联 | P0 |
| Point | clustered/exact | cubemap/dual paraboloid/trace | 可选 emitter | P0 |
| Spot | clustered/exact | perspective shadow | 可选 emitter | P0 |
| Rect/Disk | LTC/importance | provider-specific | emitter sampling | P1 |
| Sphere/Capsule | area approximation | contact/trace | emitter sampling | P2 |
| Sky/Environment | miss/IBL | 非普通 shadow light | world radiance | P0 |
| Emissive mesh | material emission | 不复用 analytic shadow | many-light/emitter | P2 |

“支持”必须拆成 direct、shadow、GI、reflection、材质、平台和 quality profile 六个维度。枚举存在、CPU 函数存在或 provider 注册存在都不是支持证据。

### 4.3 辐射与材质能量合同

opaque 默认合同：

```text
Lo = emission
   + direct_diffuse + direct_specular
   + indirect_diffuse + indirect_specular

fd = albedo / PI
F  = Fresnel(F0, roughness, view/light)
G  = microfacet_geometry(roughness)
```

所有光源、环境、GI、反射和 display transform 都必须标明所在空间：scene-linear、exposed-linear、display-linear 或 encoded。曝光只能发生在 output boundary，不能在 provider 之间重复应用。

## 5. Unified Radiance Plan

### 5.1 Plan 输入

```text
DeviceCapability
ViewFamily
CanonicalSceneSnapshot
SceneDeltaSummary
MaterialFeatureSet
UserQualityProfile
TargetFrameTime / VRAM ceiling
HistoryValidity
Capture / deterministic policy
```

### 5.2 Plan 输出

```text
FrameLightingPlan {
    plan_revision,
    providers: { direct, shadow, gi, reflection, reconstruction },
    cluster_resolution,
    candidate_budgets,
    shadow_page_budget,
    radiance_brick_budget,
    history_decisions,
    resource_reservations,
    pass_graph,
    degradation_reasons,
}
```

计划必须是不可变的。执行过程中不能因为某个 provider 临时失败而悄悄改写另一个 provider 的输入；需要重新计划时，生成新的 `plan_revision`，并使旧提交失效。

### 5.3 统一预算账本

每个 view 维护四类预算：

- 时间：CPU prepare、GPU critical path、queue wait、P50/P95/P99。
- 显存：常驻、瞬态、history、页池、staging、回收延迟。
- 采样：light candidates、shadow samples、GI rays、reflection steps。
- 误差：空间误差、时域噪声、漏光、拖影、缺页和 provider miss。

准入顺序固定为：capability → correctness → memory → latency → quality → explain。任何预算拒绝都必须产生结构化 reason。

## 6. Direct Lighting 与 Many-light

### 6.1 Direct provider 分层

1. `ForwardExactProvider`：低灯数、高质量、正确性基线。
2. `ClusteredProvider`：屏幕/视锥 cluster，适合大量 analytic lights。
3. `ReservoirManyLightProvider`：候选、重采样、时空重用，适合高灯数和复杂 overlap。
4. `AreaLightProvider`：LTC、importance sample 或 trace；必须独立声明 bias 和 PDF。

provider 共用 `LightCandidate`、`VisibilityQuery` 和 `SurfaceClosure` 契约，但估计器和 history 不混用。

### 6.2 性能控制

不能只统计 fragment 内循环。必须分别测量灯表 dirty upload、cluster build、candidate generation、visibility、shading、temporal reconstruction 和 history invalidation。

```text
T_direct = T_light_delta
         + T_cluster/candidate
         + T_visibility
         + T_surface_shading
         + T_reconstruction
```

灯数、屏幕覆盖、可见 overlap、动态比例和材质复杂度必须作为 benchmark 变量，不得用“4096 灯”这种脱离场景的单一数字宣称扩展性。

## 7. Shadow Fabric

### 7.1 统一 visibility 查询

所有 direct、GI、reflection 的遮挡查询都通过声明式接口：

```text
VisibilityQuery {
    receiver_position,
    normal,
    source_id,
    ray_or_projection,
    bias_policy,
    temporal_key,
}
```

结果必须包含 `visibility、confidence、age、provider、generation、miss_reason`。只返回一个无来源的 float 会丢失错误诊断和历史正确性。

### 7.2 provider 矩阵

- `ConventionalShadowProvider`：首发正确性基线，明确 directional/point/spot 投影模型。
- `CachedShadowProvider`：静态 caster 和局部更新。
- `VirtualPageShadowProvider`：按需 page request、page table、resident/miss、局部失效。
- `RayVisibilityProvider`：按设备 capability 和预算准入，不作为所有档位默认依赖。

虚拟页不是通用正确性捷径。每种灯型必须说明坐标、过滤、bias、page miss 和 pool exhaustion 行为。

### 7.3 失效规则

移动 blocker、caster topology、alpha/opacity、灯变换、灯强度、相机、resize 和 DRS 都会产生不同范围的失效。失效必须带 scope，不能用“全部清空”掩盖依赖图缺失。

## 8. GI 与 Reflection Fabric

### 8.1 GI 三层覆盖

```text
Screen detail
  → 屏外 miss
World radiance cache / adaptive probes
  → cache miss 或动态高频细节
Software BVH / Hardware RT
```

屏幕空间只声明屏内覆盖；probe/brick 只声明低频世界辐射和范围；trace 负责高质量屏外补全。三者共享 GeometryScene 和 SurfaceScene 查询，但不共享未定义的 estimator 或历史。

### 8.2 Radiance brick

每个 brick 必须带：空间 identity、scenario、irradiance/specular payload、sky visibility、source revision、residency、age、validity 和 provenance。必须能显示边界、陈旧 scenario、缺页、漏光和动态物体覆盖。

### 8.3 Reflection 置信度链

```text
RT reflection
  → SSR + temporal reconstruction
  → probe/environment lookup
  → filtered environment
  → material-defined neutral result
```

roughness、Fresnel、多散射补偿、miss 和历史钳制必须在同一 scene-linear 能量合同下处理。粗糙表面不应继续消耗高成本精确 trace；镜面低粗糙度、屏幕覆盖和运动状态共同决定预算。

### 8.4 发光几何

发光几何进入 `EmitterScene` 后，面积、法线、双面策略、辐亮度、采样分布和 PDF 必须统一定义。Delta 光源和连续面积分布不得在没有共同测度的情况下强行混入 MIS。

## 9. Surface / Material / Shading IR

### 9.1 Material IR 是唯一材质输入

材质 provider 不直接读取 authoring object，也不在 draw 时临时解释旧材质格式。所有材质先编译为稳定的 `MaterialIR`：

```text
SurfaceClosure {
    base_color,
    normal,
    roughness,
    metallic,
    specular,
    emission,
    transmission,
    subsurface,
    clearcoat,
    anisotropy,
    feature_mask,
    texture_handles,
}
```

shader permutation、texture residency、lobe budget 和 AOV 由 IR 的 digest 决定。未支持的 lobe 必须在 plan 中显式拒绝或进入声明过的 profile，不允许 silently drop。

### 9.2 Forward-lit 真实绑定

首发 opaque group 采用稳定 binding contract：

```text
group 0 / binding 0  frame/view uniform
group 0 / binding 1  directional-light storage
group 0 / binding 2  punctual-light storage
group 0 / binding 3  area-light storage
group 0 / binding 4  material uniform/row
```

实际 owner 必须在 queue/draw 前创建和缓存 bind group；provider-side ABI 存在但没有真实 caller 绑定，不算实现完成。材质、视图、灯表 revision 改变时，cache key 必须包含 generation、revision、plan revision 和 resource identity。

## 10. Frame Graph 与 HDR 输出

### 10.1 唯一输出 owner

```text
Depth/GBuffer or forward surface
  → Direct + Shadow
  → GI / Reflection
  → signal reconstruction
  → fullscreen/raster composite
  → Rgba16Float scene-linear HDR target
  → exposure
  → display transform
  → present / HDR capture / EXR
```

lighting compute 可以写中间 storage buffer，也可以使用合法 storage texture；但最终输出必须由 output owner 写入真正被 display transform/present 消费的 HDR 目标。

### 10.2 禁止的伪完成

- 以 storage buffer readback 代替 HDR color target readback。
- 以白色 mesh、identity camera 或固定 ambient 代替真实资源绑定。
- 在 direct、GI、composite、display transform 多处曝光或 gamma。
- 缺资源时清零输出并报告成功。
- 用未初始化 page、旧 generation 或 stale history 继续合成。

### 10.3 HDR 验收

固定场景写入 scene-linear `0.25 / 1 / 4 / 16`，在曝光前读取 HDR target；`4/16` 必须保留。随后修改曝光和 display transform，验证最终输出变化来自该 target，而不是中间 buffer。必须保存 target readback、display output、AOV 和 frame plan。

## 11. GPU Scene、绑定和恢复

### 11.1 资源 owner

| 资源 | 唯一 owner |
| --- | --- |
| frame/view uniform | View/GPU Scene owner |
| canonical light buffers | Lighting GPU Scene |
| material rows/textures | Material GPU Scene |
| shadow pages | Shadow provider + page allocator |
| GI brick/history | GI provider |
| reflection history | Reflection provider |
| HDR target/AOV | Output owner |
| bind-group cache | Render resource owner |
| shader/PSO | Pipeline cache |

provider 只能通过公开资源句柄和不可变 frame snapshot 读取资源，不能掌握 canonical owner 的内部容器。

### 11.2 资源事务

```text
prepare → validate → encode → submit
       → completion proof → publish committed revision
```

失败、device lost、OOM、generation mismatch 或 stale plan 时不得发布 committed revision。恢复时从 canonical snapshot 重新 reconcile device-scoped resources、PSO、bind groups、history 和 output target。

### 11.3 Frame binding snapshot

每帧 draw 使用不可变 `BindingSnapshot`：

```text
BindingSnapshot {
    plan_revision,
    device_generation,
    frame_resource,
    light_resource_set,
    material_resource_set,
    view_resource,
    bind_group_identity,
}
```

queue、phase、draw recorder 和 frame graph 都只传递该 snapshot 的 identity，不允许后续阶段从全局可变状态重新猜资源。

## 12. 自动质量、LOD 与降级

### 12.1 质量不是一个枚举

`QualityProfile` 至少包含：分辨率比例、cluster 尺寸、可见灯上限、direct samples、shadow page/resolution、GI provider/scale/update rate、reflection provider/history、material lobe budget、transient VRAM ceiling、capture policy。

### 12.2 统一降级顺序

```text
DRS / transient scale
  → GI/reflection resolution and update rate
  → shadow page count/filter/update rate
  → direct candidate/sample budget
  → material lobe budget
  → provider downgrade
  → reject optional pass with explicit reason
```

降级必须保持单位、颜色空间、generation 和 energy contract 不变。禁止用降级作为改变物理量或悄悄删除输入的借口。

### 12.3 LOD 的范围

自动 LOD 不只是 mesh distance switch，还包括 geometry representation、material feature、texture residency、shadow resolution、GI brick density、reflection steps、VRS、history update rate 和 emitter sampling。每项决策都要有屏幕误差或贡献度依据。

## 13. 性能、显存和效果预算

### 13.1 三本账

每帧输出：

1. GPU ledger：每 pass、barrier、queue wait、dispatch/draw 的 P50/P95/P99/max。
2. CPU ledger：extract、delta、plan、sort、encode、upload bytes、allocation 和 lock wait。
3. Memory ledger：常驻、瞬态、history、页池、staging、PSO、deferred release 峰值。

### 13.2 初始工程目标

以 1440p/60、固定场景、固定设备、固定驱动和 warm-up 规则为基线，目标值不是当前结果：

| 项目 | 初始 P50 目标 |
| --- | ---: |
| render preparation | ≤ 1.0 ms |
| command encode | ≤ 0.5 ms |
| direct + shadow | ≤ 3.0 ms |
| GI + reflection | ≤ 4.0 ms |
| composite/output | ≤ 1.0 ms |
| transient VRAM | profile ceiling 内，超限必须降级或拒绝 |

发布报告必须同时给出 P95/P99、分辨率、场景规模、灯数、动态比例、材质复杂度和 provider 组合。

### 13.3 视觉质量指标

- HDR scene-linear image diff，而不是只比 gamma 后截图。
- direct/shadow/GI/reflection 分离 AOV。
- temporal stability：静止、慢速运动、高速运动、镜头切换。
- artifact taxonomy：漏光、拖影、闪烁、缺页、过曝、能量泄漏、法线断裂。
- 每个 profile 的误差上限、超限时的降级或拒绝策略。

## 14. 易用性、编辑器与诊断

作者体验必须从“配置参数”升级为“声明意图 + 可解释结果”：

```rust
let report = lighting.explain(&view);
```

报告至少显示：真实单位、颜色空间、mobility、贡献域、实际 provider、预算消耗、历史置信度、shadow page、GI brick、reflection miss、降级原因和修复建议。

必备 debug view：light complexity、cluster/candidate、shadow page、surface/material AOV、normal/depth/motion、GI confidence、reflection fallback、HDR false color、history age、resource generation。

问题重放包必须保存 scene hash、canonical snapshot、command sequence、camera path、provider/schema digest、quality profile、seed、GPU/driver、frame plan、telemetry、HDR target 和输出图像。

## 15. 扩展与维护合同

### 15.1 新灯型

新增灯型必须同时提供：canonical schema、物理单位、CPU reference、GPU ABI digest、bounds/culling、direct、shadow/GI/emitter 支持矩阵、质量预算、导入导出、golden scene、recovery 和 benchmark 证据。

### 15.2 新 provider

provider manifest 必须声明：capability、输入 revision、读写资源、预算、history schema、miss/failure reason、降级关系、shader/ABI digest、capture 行为和 benchmark profile。provider 不得访问另一个 provider 的私有资源。

### 15.3 CI 硬门

- lighting crate 不新增 `bevy_*` 生产依赖。
- Rust/WGSL layout hash、binding usage、frame graph read/write 一致。
- 必需 GPU job 缺硬件时失败，不是 skip。
- 所有 required path 通过 `git diff --check`、格式、契约、失败注入、recovery、最终 target readback。
- 生产光照路径不得出现 `TODO`、`placeholder`、`stand-in` 或静默 fallback。

## 16. 破坏性迁移

### 16.1 直接删除目标

- `SpineMeshPipeline` 作为生产默认路径。
- 旧 Light registry、双写 adapter 和旧 lighting API。
- lighting compute 直接把 storage buffer 当最终颜色的路径。
- `prism_render_scene` 对 `bevy_*` 的生产依赖。
- 依赖 Bevy PBR/light/render graph 的旧默认组合。

### 16.2 迁移阶段

| 阶段 | 交付 | 删除门 |
| --- | --- | --- |
| M0 | canonical scene、ABI、错误、revision、plan 合同 | contract tests |
| M1 | frame/view/light/material binding | material/light/camera 像素测试 |
| M2 | 默认 forward-lit provider | 默认路径无 Spine，缺资源显式拒绝 |
| M3 | HDR composite 写真实 target | target readback/display/present 闭环 |
| M4 | conventional shadow | blocker、移动、resize、generation |
| M5 | GI/reflection providers | 每 provider 独立图像、历史、性能证据 |
| M6 | recovery、residency、自动质量 | device loss、OOM、page pool、DRS |
| M7 | 清理 Bevy/旧 registry/旧路径 | 依赖审计、全局 placeholder 审计 |
| M8 | many-light、virtual pages、world trace | 各自 profile 的完整证据包 |

迁移期允许旧数据单向导入 canonical command；adapter 不得参与 shader 执行、反向写旧 registry 或成为默认 runtime owner。

## 17. 当前仓库状态：截至 2026-10-21

以下是当前工作树能确认的局部事实，不是整体完成声明。

### 17.1 已有基础

- `draw.rs`、`queue.rs`、`mesh_draw.rs` 已形成部分 bind-group identity、phase/draw 顺序和 frame graph usage 合同。
- `forward_lit.rs`、`mesh_pipelines.rs` 已提供真实 position/normal、view/frame、directional/punctual/area light 和 material ABI，以及 `Rgba16Float` provider-side pipeline 描述。
- `lighting_gpu.rs` 已有灯表、GI candidate、资源事务和 recovery 相关基础。
- 近期已修正 `LightingPunctualInput` 与 WGSL `PunctualLight` 的 stride/padding 对齐风险，但仍需重新编译和物理 GPU 验证。

### 17.2 仍未准入的 P0

1. 默认插件路径仍需确认并切换到真实 forward-lit provider，不能继续以 `MeshPipelines::spine(...)` 作为生产默认。
2. provider-side ABI 尚未等价于真实 caller；frame/view/light/material bind group 必须在 queue/draw 前由唯一 owner 创建并绑定。
3. 当前 `frame.rs` 已明确以 `compile_error!` 阻止伪 composite：`LightingGpuPass` 只有有限数量的 world-space surface samples，没有 screen-space surface ID、coverage、G-buffer 或按像素 radiance texture，因此不能合法映射到 `Rgba16Float` 的每个像素。下一步必须新增外部 screen-space surface/radiance producer contract，再实现真实 composite。
4. material、camera、resize、depth、light 强度/方向/颜色必须通过最终 target readback 改变真实像素。
5. device recovery 后必须重新创建 device-scoped resources、PSO、bind groups、history 和 output target。
6. `PRISM_REQUIRE_GPU=1` 缺物理 GPU 时必须失败；不能把缺 GPU 变成通过或 skip。

### 17.3 允许的准确表述

可以说：

- “照明架构和部分 GPU binding/provider 切片已建立。”
- “forward-lit provider-side ABI 已形成。”
- “正在打通真实 HDR 像素闭环。”

不能说：

- “AAA 光照系统已完成。”
- “最终 HDR 像素链已验证。”
- “默认生产路径已切换。”
- “Bevy 已移除。”

## 18. 验收矩阵

### 18.1 P0：真实 opaque HDR 像素

固定场景至少验证：

1. position、normal、albedo、roughness 改变会改变最终 HDR 像素。
2. directional、point、spot 的强度、颜色、方向、位置和 cone 改变会改变像素。
3. camera matrix、resize 和 depth occlusion 改变覆盖关系。
4. scene-linear `4/16` 在曝光前 target 中保留，不提前 clamp。
5. display transform 读取的是最终 HDR target。
6. 缺 frame、view、material、light、position 或 normal binding 时稳定失败。
7. device recovery 后 generation 更新，资源重建，像素继续正确。

### 18.2 P1：阴影

- blocker 在灯与表面之间产生遮挡。
- blocker 移动只失效受影响 shadow resources。
- page pool 满时出现明确降级和 telemetry。
- point/spot/directional 的投影边界符合 provider contract。

### 18.3 P2：GI/Reflection

每个 provider 独立提交：输入输出 schema、CPU reference/oracle、HDR image diff、运动/遮挡/history、屏外/缺页/不支持设备行为、P50/P95/P99、VRAM、overflow、miss 和降级证据。

### 18.4 发布门

```text
正确性 + 最终 HDR target + recovery
  + capability/ABI
  + 时间/显存预算
  + 质量误差/时域稳定
  + 可解释降级
  + 可重放证据
  + 旧生产路径删除
```

缺少其中任何一项，状态只能是“开发中”或“未验证”。

## 19. 推荐实施顺序

1. 收敛 canonical scene、frame/view、material 和 light owner。
2. 接通 frame/light/material/view 的真实 binding snapshot 和 bind-group cache。
3. 把真实 material binding 传入 queue/phase/draw。
4. 默认切换 forward-lit，删除 Spine 生产默认路径。
5. 将 composite 改为真实 HDR target owner。
6. 增加 target readback、camera/resize/material/light/depth 的物理 GPU required tests。
7. 完成 recovery、generation、resize、stale resource 和 device loss。
8. 接入 conventional shadow 和真实遮挡验证。
9. 接入 screen/world GI、probe/brick、SSR/environment reflection。
10. 接入 many-light、virtual pages、trace provider，并为每个 profile 生成证据包。
11. 迁出 `prism_render_scene` 的 `bevy_*` 生产依赖，删除旧 registry、旧 lighting path 和兼容 adapter。
12. 最后进行全局 `TODO`、`placeholder`、`stand-in`、静默 fallback、性能和显存审计。

## 附录 A：核心接口方向

```rust
trait CanonicalSceneStore {
    fn apply(&mut self, command: SceneCommand) -> Result<SceneDelta, SceneError>;
    fn snapshot(&self) -> Arc<CanonicalSceneSnapshot>;
}

trait GpuSceneReconciler {
    fn prepare(&mut self, delta: &SceneDelta) -> Result<UploadPlan, GpuSceneError>;
    fn commit(&mut self, receipt: SubmissionReceipt) -> Result<(), GpuSceneError>;
}

trait RadiancePlanner {
    fn build(&self, input: &PlanInput) -> Result<FrameLightingPlan, PlanError>;
}

trait RadianceProvider {
    fn manifest(&self) -> ProviderManifest;
    fn encode(&self, plan: &ProviderPlan, graph: &mut FrameGraphBuilder)
        -> Result<ProviderOutputs, EncodeError>;
}

trait OutputOwner {
    fn compose_hdr(&self, inputs: CompositionInputs) -> Result<HdrTarget, OutputError>;
    fn transform_and_present(&self, target: HdrTarget) -> Result<PresentReceipt, OutputError>;
}
```

这些名称可以调整，但以下语义不能调整：唯一 owner、强类型物理量、revision/generation、不可变 plan、显式 binding、预算准入、真实 HDR target、恢复事务和可重放 receipt。

## 附录 B：设计参考与取舍依据

本附录只记录公开资料中可验证的工程模式，不代表 Prism 复制其实现、代码或许可证边界。

| 参考 | 可借鉴事实 | Prism 的取舍 |
| --- | --- | --- |
| Unreal Engine Lumen | 动态 GI 与反射可以分开配置；屏幕追踪后接更可靠的世界/硬件路径；软件与硬件 trace 具有不同能力和成本；编辑器提供 Lumen Scene、Reflection View 等诊断视图。 | 采用 `screen → world → trace` 的 coverage 链和独立 GI/Reflection provider；把 miss、confidence、provider 和 history 暴露到诊断，不把屏幕空间 miss 当作完整 GI。 |
| Unreal Engine Virtual Shadow Maps | 虚拟化阴影页可以按需渲染，并针对高复杂几何改善裁剪效率；传统 shadow map、virtual page 和 ray-traced shadow 需要不同性能与兼容策略。 | 采用显式 `ShadowPageProvider`、page budget、resident/miss 和局部失效；保留 conventional provider 作为正确性基线，不把虚拟页当作所有灯型的前置条件。 |
| Unity Adaptive Probe Volumes | APV 按几何密度自动布置探针，以 brick 组织空间；支持流式加载，并提供 probe/brick/cell/sampling 可视化和故障排查。 | 采用 `RadianceBrick`、scenario、residency、streaming 和 probe debug view；同时保留动态 runtime radiance provider，避免把 bake-only 数据误当作完整动态 GI。 |
| NVIDIA ReSTIR | reservoir resampling 能把 many-light 直接光的候选、时空重用和重要性采样组织起来，适合高灯数，但仍需要正确的 visibility、目标函数和历史规则。 | 将 reservoir 作为 `DirectManyLightProvider` 的实现选项，不让它拥有 LightScene；把候选、visibility、PDF、bias、history 和预算纳入统一 plan。 |

参考资料：

- Epic Developer Community，`Lumen Global Illumination and Reflections`、`Lumen Technical Details`、`Shadowing`、`Lumen Performance Guide`。
- Unity Manual 6.0，`Adaptive Probe Volumes`、`Adaptive Probe Volumes Concept`、`Optimizing Adaptive Probe Volume data loading`、`Display Adaptive Probe Volumes`。
- NVIDIA Research，B. Bitterli 等，`Spatiotemporal reservoir resampling for real-time ray tracing with dynamic direct lighting`（ReSTIR）。

这些资料支持的是“分层 coverage、按需资源、可解释质量和 many-light 重采样”的设计方向；Prism 仍必须通过自身的 ABI、CPU reference、GPU readback、recovery 和 benchmark 证据来准入。

## 附录 C：证据包格式

每个 `provider × profile × backend × device × scene` 组合生成独立证据包：

| 类别 | 必含内容 |
| --- | --- |
| 环境 | commit/patch hash、OS、GPU、driver、API、编译配置 |
| 输入 | scene/asset hash、canonical snapshot、command、camera、resolution、seed |
| 计划 | provider、ABI、quality、budget、capability、降级 reason |
| 图像 | HDR target readback、display output、AOV、reference、误差图 |
| 性能 | warm-up、样本数、CPU/GPU P50/P95/P99/max、queue wait |
| 内存 | 常驻/瞬态 VRAM、history、页池、staging、峰值、回收延迟 |
| 故障 | OOM、pool full、stale revision、device loss、recovery、缺资源 |
| 重跑 | 精确命令、必需硬件、配置、输出索引、内容 hash |

没有物理 GPU、最终 target readback 或原始性能数据时，状态只能是“未验证”，不能从相近设备、相近 provider 或 storage-buffer parity 推断完成。
