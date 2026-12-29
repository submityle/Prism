# Prism 次时代 AAA 光照 / GI 系统设计 v16

> 版本：v16.0  
> 日期：2026-10-21  
> 状态：生产架构设计、破坏性升级合同、实现路线与验收门；不是整体完成声明。  
> 适用范围：Prism 原生渲染生产链；不代表当前代码已经实现本文件全部能力。

## 0. 执行摘要

Prism 当前缺少的不是一个孤立的 `LightPlugin`，而是一条从真实场景数据到最终 HDR 像素的完整光照生产链：

```text
作者输入 / 导入 / 运行时命令
  -> Canonical Scene
  -> GPU Scene / Residency
  -> Per-view Radiance Plan
  -> Depth + Surface/GBuffer
  -> Visibility / Direct / GI / Reflection
  -> Reconstruction / Composite
  -> Scene-linear HDR target
  -> Exposure / Display Transform / Present
  -> Readback / Telemetry / Replay Evidence
```

v16 将系统收敛为 **Unified Radiance Fabric**。它不是把所有算法揉成一个“大光照模块”，而是统一以下生命周期：身份、单位、版本、资源代际、预算、历史、失效、恢复、诊断和最终输出。Direct、Shadow、GI、Reflection、Environment、Emission 仍然拥有独立 provider 和估计器。

本版本允许破坏性更新：旧 Light API、旧 lighting registry、Spine 白色管线、Bevy lighting 兼容层都不属于长期目标。迁移期间可以存在短期 adapter，但必须有删除门和零引用证明。

## 1. 设计结论

### 1.1 必须坚持的硬规则

1. `CanonicalScene` 是 CPU 语义唯一权威；GPU Scene 只负责资源化、驻留和提交生命周期。
2. `RadiancePlanner` 是每视图 provider、质量、预算、历史和降级的唯一决策入口。
3. Opaque surface 只能有一个最终 HDR color owner；中间 storage buffer 不是最终画面。
4. 必须存在真实的 position、normal、material、view、light 和 HDR target binding；白色 mesh、identity camera、固定 ambient、零光源不能算完成。
5. 缺少必要资源时必须显式 `Rejected`，带结构化原因；不得清零后报告成功，不得读旧 generation 或 stale history。
6. 每个质量降级都必须写入 immutable frame plan 和 telemetry。
7. Direct、GI、Reflection 的 estimator、history 和 invalidation key 独立管理；共享的是场景查询和资源生命周期，不是未经定义的采样量。
8. 曝光只在 output boundary 发生一次；provider 间统一使用 scene-linear radiance。
9. 所有性能目标必须绑定设备、后端、分辨率、场景、材质复杂度、灯覆盖率和质量档；不允许用单一灯数宣传扩展性。
10. 没有 HDR target readback、视觉回归、故障恢复和性能分位证据，不得标记为 AAA production ready。

### 1.2 参考产品的可复用工程原则

参考 UE5 Lumen、Virtual Shadow Maps、Unity Adaptive Probe Volumes 等公开资料时，只吸收工程模式，不复制代码、私有 shader 或实现。可借鉴的模式是：动态 GI 与反射分层、虚拟阴影页、按几何密度布置 probe brick、可视化与 profile 驱动的降级。UE 官方文档也明确把 mobility 与预计算、实时和混合阴影路径关联起来；Unity 文档把 Adaptive Probe Volume 描述为按场景几何密度自动组织的 probe brick 结构。Prism 仍需建立自己的 Rust/WGSL ABI、reference oracle 和性能证据。

### 1.3 v15 与 v3.1 的合并结果

| 主题 | v15 贡献 | v3.1 贡献 | v16 定稿 |
| --- | --- | --- | --- |
| 架构 | 权威域、plan、revision、evidence | 实现规格与预算表 | 以权威域承载可替换 provider |
| 灯 | Direct/Shadow/GI/Reflection 合同 | 8 类灯、单位、mobility、IES | 灯意图与执行 provider 分离 |
| 阴影 | visibility contract、失效、恢复 | VSM 页池、CSM、PCSS | conventional 为正确性基线，VSM 为按能力准入 |
| GI | 屏幕/世界/trace 分层 | probe、软件 BVH、ReSTIR 方向 | 三类 estimator 独立 history、统一能量合同 |
| 性能 | P50/P95/P99、budget ledger | H1-H4、页池和资源表 | 目标值与硬验收门分开，禁止脱离场景承诺 |
| 迁移 | 删除门、生产边界 | crate 与路线 | 先像素链，后能力扩展，最后删除旧栈 |

## 2. 产品目标与非目标

### 2.1 产品目标

- PBR opaque 真实像素链：mesh -> surface data -> direct/shadow -> HDR target。
- Directional、point、spot、rect/disk、sky/environment 和 emissive surface 的可组合表达。
- Conventional shadow、cached shadow、virtual page shadow 和可选 trace visibility。
- 屏幕空间细节、世界空间 probe/brick、软件或硬件 trace 的分层 GI。
- SSR、probe/environment 和可选 trace reflection 的置信度合成。
- 质量档、动态分辨率、采样预算、更新频率、页池和 history 的联合控制。
- 编辑器 explain、调试视图、性能报告、可复现 frame capture 和恢复诊断。
- 为透明、毛发、皮肤、水、体积和 NPR 保留 closure/AOV 扩展点，但不把它们伪装成首发能力。

### 2.2 首发生产基线

首发基线只要求一条完整、可读回、可恢复的链：

```text
真实 mesh position/normal
  -> 真实 view/frame binding
  -> 真实 MaterialIR row
  -> direct light + conventional shadow
  -> scene-linear Rgba16Float HDR target
  -> exposure/display transform/present
```

在这条链通过之前，GI、VSM、many-light、SSR 和 RT 都只能作为未准入扩展。

### 2.3 非目标

- 不把世界编辑、资产 Cook、玩法规则、网络同步和物理求解塞进光照核心。
- 不复制商业引擎源码、私有算法实现或受限制的 shader。
- 不承诺所有设备都运行最高质量；低端设备必须通过显式 profile 降级。
- 不把 API 数量、枚举数量、占位 provider 或 shader 片段当作完成证据。
- 本版本不把 Nanite/虚拟几何、云、毛发、水和 ML 降噪列为首发强依赖。

## 3. 总体架构

### 3.1 十个权威域

| 权威域 | 负责内容 | 禁止事项 |
| --- | --- | --- |
| `GeometryScene` | mesh、instance、bounds、velocity、occlusion identity | provider 私改 canonical 几何 |
| `SurfaceScene` | MaterialIR、纹理、normal、closure、emission | draw 时重新解释旧材质 |
| `LightScene` | analytic lights、单位、mobility、importance、linking | shader 直接修改灯表 |
| `EmitterScene` | emissive surface、面积、PDF、辐亮度 | 把 delta light 混入连续 MIS |
| `VisibilityScene` | depth、shadow、trace acceleration、visibility history | 返回无来源的裸 float |
| `RadianceScene` | probe/brick/cache、scenario、residency | 用 stale cache 冒充有效 GI |
| `ViewScene` | camera、jitter、viewport、exposure、view family | 使用 identity camera 作为生产 fallback |
| `PlanScene` | capability、quality、budget、provider、pass graph | provider 临时改写计划 |
| `OutputScene` | HDR target、AOV、display transform、capture | 中间 buffer 冒充最终目标 |
| `EvidenceScene` | plan、telemetry、readback、replay、benchmark | 无证据标记完成 |

每个域只有一个 owner。provider 只能读取稳定快照，并写入自己声明的输出资源。

### 3.2 唯一数据流

```text
Command / Import
  -> Canonical mutation + ChangeJournal
  -> SceneDelta
  -> GPU reconcile + residency transaction
  -> Capability / Quality / Budget planning
  -> Visibility and candidate preparation
  -> Surface shading
  -> Direct / GI / Reflection reconstruction
  -> HDR composition
  -> Display / Present / Capture
```

跨阶段写回必须通过 `ChangeJournal` 或新的 `plan_revision`。执行阶段只读同一个 immutable plan，不能在 pass 失败时静默改用另一套输入。

### 3.3 资源身份

所有长期资源和 frame-scoped binding 至少携带：

```text
handle + generation + resource_revision + plan_revision + schema_digest
```

历史纹理额外携带：分辨率、jitter、camera cut epoch、scene epoch、material epoch、producer、validity 和 age。

## 4. Canonical Light 与 Material 合同

### 4.1 作者 API 表达意图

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

作者层只表达物理或艺术意图。进入 canonical scene 时完成单位校验、颜色空间转换、负值拒绝、稳定 identity、source revision 和变更 journal。

### 4.2 灯型支持矩阵

| 灯型 | Direct | Shadow | GI/Emitter | 首发级别 |
| --- | --- | --- | --- | --- |
| Directional | exact/clustered | conventional、CSM、VSM | environment 关联 | P0 |
| Point | clustered | cube/trace | 可选 emitter | P0 |
| Spot | clustered | perspective shadow | 可选 emitter | P0 |
| Rect | LTC/importance | provider-specific | emitter sampling | P1 |
| Disk | LTC/importance | provider-specific | emitter sampling | P1 |
| Sphere/Capsule | area approximation | contact/trace | emitter sampling | P2 |
| Sky/Environment | miss/IBL | 非普通 shadow light | world radiance | P0 |
| Emissive mesh | material emission | 不复用 analytic shadow | many-light/GI | P2 |

“支持”必须分别证明 direct、shadow、GI、reflection、材质、平台和 quality profile；注册枚举不等于支持。

### 4.3 五条正交轴

灯的执行行为由以下轴独立决定：

1. 形状：directional、point、spot、rect、disk、sphere、capsule、sky、emissive。
2. 单位：lux、lumen、candela、nit、EV；单位转换只发生在代理层。
3. 修饰：IES、光函数、软半径、源长度、色温、barn doors、channel mask。
4. mobility：static、stationary、movable。
5. 策略：shadow、indirect/specular 权重、volume、linking、更新频率和预算优先级。

### 4.4 Mobility 语义

| Mobility | Direct | Shadow | Indirect | 运行时策略 |
| --- | --- | --- | --- | --- |
| Static | 可烘焙或实时 | 烘焙/缓存 | lightmap/probe/brick | 变化触发离线或区域重建 |
| Stationary | 实时 | 缓存 + 局部失效 | 预计算 + 动态补偿 | 限制强度、颜色和位置变化 |
| Movable | 实时 | 实时 provider | probe + screen + trace | 完整预算 |

### 4.5 MaterialIR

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

shader permutation、纹理驻留、lobe budget 和 AOV 由 `MaterialIR.digest` 决定。未支持 lobe 必须显式 `Rejected` 或进入声明过的 profile，不得静默丢弃。

## 5. Per-view Radiance Plan

### 5.1 输入

```text
DeviceCapability
BackendFeatureSet
ViewFamily
CanonicalSceneSnapshot
SceneDeltaSummary
MaterialFeatureSet
UserQualityProfile
FrameTime / VRAM ceiling
HistoryValidity
Capture / Deterministic policy
```

### 5.2 输出

```text
RadiancePlan {
    plan_revision,
    providers: { direct, shadow, gi, reflection, reconstruction },
    surface_path: Forward | Deferred,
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

计划必须不可变。重新规划必须生成新的 `plan_revision`，使旧提交和旧临时资源失效。

### 5.3 四类预算

- 时间：CPU prepare、GPU critical path、queue wait、P50/P95/P99。
- 显存：常驻、瞬态、history、页池、staging、回收延迟。
- 采样：light candidates、shadow samples、GI rays、reflection steps。
- 误差：空间误差、时域噪声、漏光、拖影、缺页、provider miss。

准入顺序固定为：`capability -> correctness -> memory -> latency -> quality -> explain`。被拒绝的 pass 必须给出结构化 reason。

## 6. 真实像素链与输出 owner

### 6.1 推荐首发路径：Deferred surface path

首发完整链建议采用真实 screen-space surface producer：

```text
Opaque mesh raster
  -> depth
  -> GBuffer / Surface textures
     position or reconstructable depth
     normal
     material id / closure data
     velocity
     coverage / surface validity
  -> direct + shadow compute/raster
  -> GI / reflection
  -> signal reconstruction
  -> composite
  -> Rgba16Float scene-linear HDR target
  -> exposure + display transform
```

Forward path 可以保留为低复杂度或兼容 profile，但不能把 world-space sample buffer 直接映射成全屏颜色，也不能用 storage-buffer readback 代替最终 HDR target 证据。

### 6.2 首发 binding contract

```text
group 0 / binding 0  frame/view uniform
group 0 / binding 1  directional-light storage
group 0 / binding 2  punctual-light storage
group 0 / binding 3  area-light storage
group 0 / binding 4  MaterialIR row/uniform
```

真实 owner 必须在 queue/draw 前创建和缓存 bind group。cache key 至少包含 resource identity、generation、revision 和 plan revision。

### 6.3 HDR 验收

固定场景分别输出 scene-linear `0.25 / 1 / 4 / 16`，在曝光前读取 HDR target；`4` 和 `16` 必须保留。再改变曝光和 display transform，验证最终画面变化确实来自该 target，而不是中间 buffer。

## 7. Direct Lighting 与 Many-light

### 7.1 Provider 分层

1. `ForwardExactProvider`：低灯数、高质量、CPU oracle 对齐的正确性基线。
2. `ClusteredProvider`：按屏幕/视锥 cluster 管理 analytic light。
3. `ReservoirManyLightProvider`：候选、重要性采样、时空重用。
4. `AreaLightProvider`：LTC、importance sampling 或 trace；显式记录 bias 与 PDF。

所有 provider 共用 `LightCandidate`、`VisibilityQuery`、`SurfaceClosure`，但不共享未定义的 estimator history。

### 7.2 性能模型

```text
T_direct = T_light_delta
         + T_cluster_or_candidate
         + T_visibility
         + T_surface_shading
         + T_reconstruction
```

benchmark 必须覆盖灯数、屏幕覆盖率、可见 overlap、动态比例、材质复杂度、阴影比例和分辨率。`4096 lights` 只能是一个 workload 维度，不是独立的 AAA 保证。

## 8. Shadow Fabric

### 8.1 统一 visibility 查询

```text
VisibilityQuery {
    receiver_position,
    normal,
    source_id,
    ray_or_projection,
    bias_policy,
    temporal_key,
}

VisibilityResult {
    visibility,
    confidence,
    age,
    provider,
    generation,
    miss_reason,
}
```

Direct、GI、Reflection 的遮挡查询都必须保留来源、置信度和 miss 原因。

### 8.2 Provider 矩阵

- `ConventionalShadowProvider`：P0 正确性基线，明确 directional/point/spot 投影模型。
- `CachedShadowProvider`：静态 caster 和局部更新。
- `VirtualPageShadowProvider`：page request、page table、resident/miss、局部失效。
- `RayVisibilityProvider`：按 capability 和预算准入，不作为所有档位默认依赖。

虚拟页不是正确性捷径。每种灯型必须说明坐标、过滤、bias、page miss 和 pool exhaustion 行为。

### 8.3 失效

移动 blocker、caster topology、alpha/opacity、灯变换、灯强度、相机、resize 和 DRS 都产生不同范围的失效。失效必须带 scope；不能用全量清空掩盖依赖图缺失。

## 9. GI Fabric

### 9.1 三层 estimator

```text
Screen detail
  -> 屏外 miss
World radiance cache / adaptive probes
  -> cache miss 或动态高频细节
Software BVH / Hardware RT
```

- 屏幕空间：只覆盖屏内，半分辨率或按 profile 采样，必须带 hit confidence。
- Probe/brick：提供低频世界辐射、天空遮蔽和稳定 fallback，支持 scenario、脏区和驻留。
- Trace：补屏外、高频和动态遮挡；软件 BVH 是默认可移植后端，硬件 RT 是可选 provider。

三者共享 GeometryScene、SurfaceScene 和 visibility contract，但 estimator、history 和失效条件独立。

### 9.2 RadianceBrick

每个 brick 至少包含：空间 identity、scenario、irradiance/specular payload、sky visibility、source revision、residency、age、validity、provenance。

必须能够显示：边界、缺页、陈旧 scenario、漏光、动态物体覆盖和 probe 插值权重。

### 9.3 能量与 MIS

环境项与 probe 不能在同帧重复加入。屏幕追踪、probe 和 emitter sampling 只有在拥有兼容 PDF/测度时才能做 MIS；delta light 不得硬塞进连续面积光采样。

## 10. Reflection Fabric

```text
Trace reflection
  -> SSR + temporal reconstruction
  -> probe/environment lookup
  -> filtered environment
  -> material-defined neutral result
```

反射质量由 roughness、Fresnel、屏幕覆盖、运动状态、历史置信度和预算共同决定。粗糙表面不应继续消耗高成本精确 trace。SSR miss、屏幕边界和历史拒绝必须显式进入 probe/environment fallback，并写入 debug reason。

## 11. 时域、降噪与质量档

### 11.1 History

Direct、GI、Reflection 各自维护 history。重投影必须检查 motion vector、深度、法线、material identity、camera cut、resolution、scene epoch 和 provider generation。

失效条件包括：相机 cut、resize、DRS 分辨率切换、灯/材质 revision 跳变、几何 topology 变化、scenario 变化和设备恢复。

### 11.2 质量档

| 档位 | 目标设备 | GI | Reflection | 光源规模 | 阴影 | 语义 |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | 集显/低端 | probe/brick | environment/probe | 16 | 主光 conventional | 保正确、低采样 |
| H2 | 主流独显 | screen + probe | SSR + probe | 64-512 | 主光 VSM/缓存 | 平衡档 |
| H3 | 高端独显/主机高档 | screen + world trace | SSR + trace | 512-4096 | 多灯 VSM/trace | 高质量实时 |
| H4 | 离线/参考 | path/reference | path/reference | workload-defined | reference | 只作金样与离线验证 |

H1 到 H3 的降级必须单调：更少采样、更低更新率、更小范围、更低分辨率或更低 provider 成本；不能因为降档而增加能量或引入未声明的高频伪影。

### 11.3 自动质量控制

控制器输入：GPU P95/P99、显存压力、page miss、history confidence、屏幕空间误差、相机运动、灯 overlap 和温度/功耗策略。

控制器输出：DRS、采样数、更新频率、shadow page budget、probe update budget、reflection step、history length 和 provider enablement。输出必须受 profile 上下限约束，并记录解释。

## 12. 性能、内存与调度

### 12.1 PassDecl

每个 pass 声明：reads、writes、queue domain、async capability、budget、history、failure mode、provider 和 debug labels。编译器检查拓扑无环、资源用途合法、预算不超上限。

### 12.2 预算目标与硬门

以下是 H2 目标初值，不是未经实测的完成承诺：

| 项目 | 目标 | 硬门 |
| --- | --- | --- |
| CPU prepare | <= 0.8 ms P50 | P95 必须有 profile 解释 |
| GPU lighting critical path | 约 4.3 ms @ 1440p | 以 workload matrix 的 P95 为准 |
| HDR target composite | <= 0.5 ms | 不得绕过真实 target |
| 4096 灯 workload | 斜率目标 <= 25% | 必须绑定 overlap/coverage/material |
| VSM page update | 预算封顶 | 缺页必须可解释 |
| transient VRAM | profile 上限 | 超限必须拒绝或降档 |

硬门不是“平均帧率达标”，而是 P50/P95/P99、显存峰值、缺页、历史稳定性和视觉误差同时通过。

### 12.3 H2 初始资源预算

| 资源 | 目标上限 |
| --- | ---: |
| BLAS/TLAS（2M 三角 workload） | 130 MB |
| VSM 双缓冲页池 | 96 MB |
| probe/brick 常驻 | 64 MB |
| 灯表、树、emitter | 8 MB |
| IES/光函数图集 | 32 MB |
| 中间目标与 history | 40 MB |

这些数字必须在目标硬件上实测并按后端、分辨率和内容规模拆分；不能作为所有场景的固定承诺。

## 13. 易用性与诊断

### 13.1 最小作者入口

```rust
app.add_plugins(LightingPlugin::new(LightingProfile::auto()));

lighting.add_light(
    Light::spot()
        .candela(1_500.0)
        .outer_angle_deg(25.0)
        .shadow(ShadowIntent::Medium),
);

lighting.profile().with_quality(Quality::High);
let report = lighting.explain(&scene);
```

单位必须显式；默认值克制；非法输入结构化报错；profile 不得偷偷改变物理语义。

### 13.2 编辑器和运行时诊断

必须提供：

- 每灯 direct/shadow/GI/specular 成本。
- cluster overlap、candidate 数、reservoir age 和 rejection reason。
- shadow page resident/miss、pool 使用和失效范围。
- probe brick 边界、漏光、scenario、驻留和更新 age。
- SSR coverage、trace miss、history confidence 和 temporal clamp。
- HDR target、exposure、display transform、AOV 与最终呈现对比。
- 一键导出 frame plan、telemetry、scene hash、resource revision 和 replay seed。

## 14. 扩展性与维护性

### 14.1 新灯型施工单

新增灯型必须同时完成：

1. 作者组件和单位/范围校验。
2. `LightSceneProxy` 和 canonical serialization。
3. `repr(C)` ABI 或统一 Material/Light IR payload。
4. direct sampler、visibility adapter、shadow adapter。
5. GI/emitter 语义或明确 `Unsupported`。
6. quality/budget 表项和 explain reason。
7. CPU oracle、视觉金样、性能快照和恢复测试。

新灯型不应要求修改已有主循环；扩展点应位于数据数组、sampler registry 和 capability table。

### 14.2 Crate 边界

建议依赖方向：

```text
prism_lighting_abi
  <- prism_light
  <- prism_visibility
  <- prism_shadow
  <- prism_gi
  <- prism_reflection
  <- prism_lighting_debug
  <- prism_render_app adapter
```

lighting 核心禁止直接依赖 `bevy_*`。迁移期只能由上层 adapter 注入 snapshot、command 和 resource handle。

### 14.3 单一真相

- 单位换算只在 canonical proxy 层。
- PDF 只在 sampler/estimator 层。
- 页预算只在 planner/allocator 层。
- ABI 只在 abi crate 和代码生成器中定义。
- 曝光只在 output boundary。
- owner 只由资源图声明，不允许 provider 私有复制。

## 15. 破坏性迁移方案

### 15.1 迁移顺序

1. 建立 `CanonicalScene`、Light/Material IR、revision/generation 和 ABI digest。
2. 建立真实 frame/view/light/material bind-group owner。
3. 建立 surface/GBuffer producer 和真实 HDR target consumer。
4. 完成 direct + conventional shadow 像素闭环。
5. 接入 plan、budget、telemetry、readback 和故障注入。
6. 接入 GI probe/screen/trace provider，分别验收。
7. 接入 SSR/probe/trace reflection，分别验收。
8. 接入 VSM、many-light、自动质量控制和编辑器 explain。
9. 迁移所有调用方，删除旧 registry、Spine shader、旧 recovery 分支和 Bevy lighting adapter。
10. 运行零引用检查、全量视觉/性能/恢复 CI 后删除旧模块。

### 15.2 删除门

以下条件全部满足后才能删除旧栈：

- 默认生产路径完全走新 plan 和 output owner。
- 所有正式样例不再创建旧 light registry。
- `rg` 无生产代码引用 Spine provider、旧 Light API 或 Bevy lighting adapter。
- 新路径通过真实 HDR target readback、GPU recovery 和 device generation 测试。
- 新旧路径的迁移期差异有记录，未覆盖行为有明确 `Rejected` 或 profile 说明。
- `git diff --check`、静态边界检查、单元测试、GPU 测试和视觉金样全部通过。

## 16. 当前仓库状态与实现缺口

截至 2026-10-21，本仓库已经具备部分实现基础，但不能据此宣称 v16 完成：

### 已有基础

- forward-lit provider 已有真实 position/normal、view matrix、灯 ABI、material ABI 和 `Rgba16Float` 目标约束。
- 默认 mesh provider 已切换到 `MeshPipelines::forward_lit`。
- dynamic bind-group sidecar、frame graph buffer usage 和 lighting GPU table/revision 基础已经存在。
- direct/GI shader 片段、light upload transaction、generation/recovery 基础已经存在。
- 最近的生产边界变更会在缺少 screen-space surface/radiance 输入时 fail closed。

### 当前硬缺口

- 仍缺真实 screen-space surface/GBuffer producer，不能把最多 1024 个 world-space samples 映射为全屏 HDR 输入。
- frame/view/light/material 的真实 bind-group owner 尚未完整接入 queue/draw 前的调用路径。
- 当前 MaterialParameterBuffers 与 forward-lit 所需的 MaterialIR/ForwardLitMaterial 布局仍需统一。
- composite 输入契约尚未满足时，`compile_error!` 是正确的安全门，不能删除后用伪全屏映射替代。
- conventional shadow 的真实遮挡闭环、GI/reflection provider 的独立 history 和最终 HDR readback 仍需补齐。
- Bevy 生产依赖和 `prism_render_scene` 迁移尚未完成，不能提前删除 workspace 级依赖。

本节是仓库状态记录，不是设计目标。实现工作必须以代码、测试和 GPU 证据更新本节。

## 17. 验收矩阵

### 17.1 像素正确性

- 改变 albedo，最终 HDR target 对应像素改变。
- 改变灯强度、颜色、方向和位置，最终 HDR target 发生可解释变化。
- 改变 camera、resize、depth 和 coverage，屏幕输出覆盖正确。
- scene-linear `4/16` 在 exposure 前不被提前 clamp。
- display transform 只读取正式 HDR target。
- 缺 material/light/view binding 时明确拒绝，不输出伪成功。

### 17.2 光照与能量

- 8 类灯的单位换算和 CPU oracle 一致。
- direct diffuse/specular、emission、GI、reflection 的空间和曝光合同一致。
- 环境光与 probe 不重复计入。
- 粗糙度、Fresnel、多散射补偿在不同 profile 下保持单调行为。

### 17.3 性能与稳定性

- 场景集覆盖：室内、室外、动态物体、大灯量、镜面、probe 边界、大世界流式。
- 每个场景记录 P50/P95/P99、GPU critical path、CPU prepare、VRAM 峰值、page miss、history confidence 和视觉误差。
- 实体 GPU 测试不得静默 skip；软件适配器只能作为单独能力档。
- 设备丢失、resize、pipeline miss、资源 generation 变化后能恢复并继续绘制。

### 17.4 证据包

每次基准或失败至少保存：

```text
scene_hash
plan_revision
light/material/geometry revision
device/backend/capability
quality profile
frame plan
telemetry
HDR target readback
display output
AOV / debug views
replay seed
```

## 18. 实施路线

| 阶段 | 内容 | 退出标准 |
| --- | --- | --- |
| M0 | ABI、IR、owner、revision、plan skeleton | 布局 hash、边界 lint、plan explain 通过 |
| M1 | surface/GBuffer、真实 bind group、direct + conventional shadow | HDR target readback 通过 |
| M2 | MaterialIR、cluster direct、cached shadow、telemetry | PBR opaque 基线和恢复测试通过 |
| M3 | probe/brick、screen GI、独立 history | 室内/室外/动态 GI 金样通过 |
| M4 | SSR/probe reflection、时域重建、DRS | reflection 单调降级和接缝测试通过 |
| M5 | VSM、many-light、emitter sampling、自动质量 | budget/quality matrix 通过 |
| M6 | trace backend、离线参考、导入器和工具链 | capability matrix、replay、CI 完成 |
| M7 | 删除旧 registry、Spine、Bevy lighting adapter | 零引用和生产边界检查通过 |

M1 是当前最关键的垂直切片。没有 M1 的真实像素证据，继续堆叠 GI、VSM 或 many-light 只会扩大数据孤岛。

## 19. 风险与决策

| 决策 | v16 结论 |
| --- | --- |
| 硬件 RT | 可选 provider，不作为首发硬依赖 |
| 阴影 | conventional 先做正确性，VSM 后做可扩展页池 |
| GI | probe/brick 提供稳定低频，screen 提供细节，trace 提供屏外高频 |
| 降噪 | 首发使用可解释的时空/方差方法，不依赖 ML |
| Forward vs Deferred | Deferred 为完整像素链主路径，Forward 为受限 profile |
| Lightmap | 只作为静态场景 provider，不取代动态 GI 合同 |
| Portal | 不进入首发核心，保持为未来场景优化扩展 |
| 旧 API | 允许破坏性删除，adapter 只保留到删除门 |
| 4096 灯 | 作为 workload，不作为脱离场景的产品承诺 |

主要风险：screen-space surface producer 延迟、bind-group owner 不清晰、Material ABI 分裂、VSM 页 miss、probe 漏光、history stale、GPU recovery 资源代际错误、Bevy 迁移与渲染生产链互相阻塞。

## 20. 参考资料与边界

以下公开资料只用于理解产品级工程模式，不构成 Prism 的实现或许可证来源：

- Epic：Virtual Shadow Maps、Shadowing、Hardware Ray Tracing、Lumen 公开文档。
- Unity：Adaptive Probe Volumes 和 HDRP Probe Volume 公开文档。
- NVIDIA：RTXDI/ReSTIR 等公开论文和技术资料，用于 many-light 候选与时空重用的算法参考。

参考资料必须重新映射到 Prism 的 canonical scene、ABI、planner、budget、recovery 和证据体系；任何外部产品的“默认支持”都不能直接转化为 Prism 的“已实现”。

## 附录 A：最小契约集合

```text
CanonicalLight
LightSceneProxy
MaterialIR
VisibilityQuery / VisibilityResult
RadianceBrick
HistoryKey / HistoryValidity
PassDecl
RadiancePlan
ResourceHandle { handle, generation, revision }
TelemetrySnapshot
EvidenceBundle
```

## 附录 B：完成定义

本方案只有在以下条件全部满足时才能从“设计完成”升级为“系统完成”：

1. 默认生产路径使用真实 surface、view、material、light 和 HDR target。
2. Direct、Shadow、GI、Reflection 至少各有一个真实 provider 和可读回证据。
3. 所有 provider 的预算、历史、失效、恢复和拒绝原因可观测。
4. 质量档降级单调，且不会因为降档增加能量或产生静默错误。
5. GPU readback、视觉金样、P50/P95/P99、VRAM 和 recovery CI 通过。
6. 旧生产路径、Spine 白色管线和 Bevy lighting 兼容层达到删除门并被移除。

