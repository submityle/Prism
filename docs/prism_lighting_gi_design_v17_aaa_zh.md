# Prism 次时代 AAA 光照 / GI 系统设计 v17

> 版本：v17.0  
> 日期：2026-10-21  
> 状态：生产架构基线与破坏性升级方案；不是当前代码完成声明。  
> 范围：Prism 原生渲染链中的 Light、Shadow、Direct、GI、Reflection、Temporal、Quality、Diagnostics 与 HDR 输出。  
> 兼容策略：允许破坏性更新；旧 Light API、旧 registry、Spine 白色管线和 Bevy lighting adapter 只保留到删除门。

## 0. 一句话结论

Prism 缺少的不是一个孤立的 `LightPlugin`，而是一条从真实场景数据到最终 HDR 像素的统一辐射生产链：

```text
Authoring / Import
  -> Canonical Scene
  -> GPU Scene / Residency
  -> Per-view Radiance Plan
  -> Depth + Surface/GBuffer
  -> Visibility / Direct / GI / Reflection
  -> Temporal Reconstruction
  -> Scene-linear HDR Target
  -> Exposure / Display Transform / Present
  -> Readback / Telemetry / Replay Evidence
```

本版本把系统定义为 **Unified Radiance Fabric**。它统一身份、单位、版本、资源代际、预算、历史、失效、恢复和证据，但不把所有算法揉成一个大模块。Direct、Shadow、GI、Reflection、Environment、Emission 仍然由独立 provider 负责。

## 1. v17 相对既有方案的升级

v3.1 解决了灯型、GI 层次、预算和验收矩阵；v16 解决了权威域、计划、版本和生产边界。v17 进一步做四件事：

| 升级点 | 旧问题 | v17 定案 |
| --- | --- | --- |
| 像素链 | per-surface sample 容易被误当成逐像素结果 | 只有 GBuffer/HDR target producer 才能进入最终合成 |
| GBuffer | position、surface-id、coverage、格式和 bind group 没有闭合 | 定义必需 attachment、validity、格式 profile 和 owner |
| 算法准入 | 注册 recipe 容易被误认为已实现 | provider 必须同时拥有 contract、graph、backend、readback、金样和预算证据 |
| 性能承诺 | 单独写灯数和毫秒数容易脱离场景 | 使用 workload matrix、P50/P95/P99、显存、带宽、page miss 和视觉误差 |
| 降级 | 只关功能会产生能量跳变、历史污染和视觉断裂 | 由 `QualityResolver` 编译不可变 plan，所有降级单调且可解释 |
| 维护 | Light、GI、Shadow 各自维护资源生命周期 | 统一 `ResourceHandle + generation + revision + validity` |

## 2. 目标与非目标

### 2.1 目标

- 真实 opaque 像素链：mesh -> surface -> direct/shadow -> scene-linear HDR。
- Directional、point、spot、rect/disk、sky/environment、emissive surface 的统一表达。
- Conventional shadow 作为正确性基线；VSM、PCSS、contact shadow 作为能力 provider。
- Probe/brick、screen-space、software trace、hardware trace 的分层 GI。
- SSR、probe/environment、planar、trace reflection 的置信度合成。
- 动态分辨率、采样预算、shadow page、history 和 GPU/VRAM 压力的联合控制。
- 编辑器 explain、AOV、debug view、capture、replay、性能报告和恢复诊断。
- 允许 PBR、NPR、透明、毛发、皮肤、水和体积使用同一基础契约扩展，而不是复制一套渲染资源。

### 2.2 非目标

- 不把玩法、网络、物理、资产 Cook 或世界编辑器写进光照核心。
- 不复制任何商业引擎源码、私有 shader 或受限实现。
- 不把硬件 RT、bindless、work graph、mesh shader 作为 WebGPU-first 的硬依赖。
- 不把 Nanite、云、毛发、水、ML 降噪和离线路径追踪列为首发硬依赖。
- 不用“有枚举、有 shader、有 pass”替代真实输出、读回、恢复和性能证据。

### 2.3 首发生产基线

首发必须先完成一条小而真实的链：

```text
opaque mesh
  -> depth + position/normal/material/coverage
  -> view/light/material binding
  -> one direct-light provider
  -> one shadow provider
  -> Rgba16Float scene-linear HDR
  -> exposure/display transform/present
```

在这条链通过真实 GPU readback、视觉金样和设备恢复前，GI、VSM、many-light 和 trace 只能作为未准入扩展。

## 3. 产品级工程原则

参考高端实时渲染产品时，只吸收公开可验证的工程模式：动态 GI 与反射分层、虚拟阴影页、按几何密度组织 probe、many-light 的候选与时空重用、统一质量和诊断系统。Prism 的实现必须重新落到自己的 Rust/WGSL ABI、资源生命周期和测试 oracle 上。

### 3.1 九条硬规则

1. `CanonicalScene` 是 CPU 语义权威；GPU Scene 只负责资源化、驻留和提交。
2. `RadiancePlanner` 是每视图 provider、质量、预算、历史和降级的唯一决策入口。
3. Opaque surface 只能有一个最终 HDR color owner；中间 storage sample 不能冒充屏幕像素。
4. 所有最终颜色都必须能追溯到真实 position、normal、material、view、light/visibility 和 HDR target。
5. 缺少必要资源时必须返回结构化 `Rejected`；不能清零后报告成功，不能读 stale generation。
6. Direct、GI、Reflection 各自管理 estimator、history、variance 和 invalidation key；共享的是场景查询和资源生命周期。
7. 所有 provider 使用 scene-linear radiance；曝光只在 output boundary 发生一次。
8. 质量降级写入 immutable frame plan 和 telemetry，不能在 pass 内偷偷改常量。
9. 性能结论必须绑定设备、后端、分辨率、场景、材质、灯覆盖率、质量档和功耗条件。

## 4. 总体架构与所有权

### 4.1 权威域

| 域 | 唯一 owner | 负责内容 |
| --- | --- | --- |
| `GeometryScene` | geometry scene | mesh、instance、bounds、velocity、occlusion identity |
| `SurfaceScene` | material scene | MaterialIR、纹理、normal、closure、emission |
| `LightScene` | lighting architecture | light intent、单位、mobility、linking、revision |
| `EmitterScene` | emitter provider | emissive triangle、area、PDF、radiance |
| `VisibilityScene` | shadow/trace provider | depth、shadow、trace acceleration、visibility history |
| `RadianceScene` | GI provider | probe/brick/cache、residency、scenario、更新队列 |
| `ViewScene` | view owner | camera、jitter、viewport、exposure、view family |
| `PlanScene` | planner | capability、quality、budget、provider、pass graph |
| `OutputScene` | output owner | HDR target、AOV、display transform、capture |
| `EvidenceScene` | diagnostics | plan、telemetry、readback、replay、benchmark |

任何模块都不能同时成为两个域的隐式 owner。ECS、编辑器、导入器和脚本只能提交 canonical mutation 或 adapter command，不能直接写 GPU buffer。

### 4.2 crate 边界

```text
prism_render_architecture
  Light IR / handles / epochs / ABI / contracts / diagnostics

prism_render_scene
  ECS adapter / extraction / view adapter / scene change publication

prism_render_app
  render lifecycle / snapshot freeze / graph recording / receipts

prism_render_shading
  BRDF / material evaluation / radiance semantics / CPU oracle

prism_render_driver_*
  device capability / queue / timestamp / trace / recovery

prism_light_gpu 或 lighting 内部模块
  packed table / dirty upload / stable slots / indirection
```

`prism_render_architecture` 不依赖运行时 ECS；`prism_render_shading` 不拥有 frame graph；`prism_render_app` 不重新解释 material 和 light 语义。

## 5. 核心数据契约

所有长期资源和 frame-scoped binding 至少携带：

```text
handle
generation
resource_revision
plan_revision
schema_digest
```

历史资源额外携带：

```text
resolution
jitter
camera_cut_epoch
scene_epoch
material_epoch
producer
validity
age
```

### 5.1 最小契约集合

```text
CanonicalLight
LightSceneSnapshot
MaterialIR
SurfaceSample
VisibilityQuery / VisibilityResult
RadianceSample / RadianceTarget
HistoryKey / HistoryValidity
PassDecl
RadiancePlan
ResourceHandle
TelemetrySnapshot
EvidenceBundle
```

### 5.2 不变量

- handle 的 generation 不匹配时拒绝读取。
- 同一 `plan_revision` 内 pass 只能读取 frozen input。
- revision 变化必须产生 `ChangeJournal` 或明确 cache effect。
- 任何输出必须声明 `target`、`space`、`producer`、`validity` 和 `confidence`。
- `Rejected`、`Degraded`、`Executed`、`ReadbackVerified` 四种状态不可混淆。
- shader ABI 的布局 hash 必须与 Rust 结构体和金样绑定。

## 6. Light 系统

### 6.1 三段式数据流

```text
Author Light Intent
  -> LightSceneProxy
  -> validated canonical record
  -> stable GPU table / SoA arrays / spatial index
  -> clustered or tiled candidate list
  -> direct/shadow/GI/emitter consumers
```

作者层表达意图，代理层完成单位、颜色空间、范围、负值和来源校验，GPU 层只消费已验证记录。

### 6.2 灯型矩阵

| 灯型 | Direct | Shadow | GI/Emitter | 首发 |
| --- | --- | --- | --- | --- |
| Directional | exact | CSM/conventional，后续 VSM | environment 关联 | P0 |
| Point | clustered | cube/conventional | 可选 emitter | P0 |
| Spot | clustered | perspective/conventional | 可选 emitter | P0 |
| Rect | LTC/importance | provider-specific | emitter sampling | P1 |
| Disk | area approximation | provider-specific | emitter sampling | P1 |
| Sphere/Capsule | bounded approximation | contact/trace | emitter sampling | P2 |
| Sky/Environment | miss/IBL | 非 punctual shadow | world radiance | P0 |
| Emissive mesh | material emission | 不复制成 analytic light | many-light/GI | P2 |

“支持”必须分别证明 direct、shadow、GI、reflection、材质、平台和 quality profile；注册枚举不算支持。

### 6.3 五条正交轴

灯行为由以下轴组合，而不是由一个巨大枚举决定：

1. 形状：directional、point、spot、rect、disk、sphere、capsule、sky、emissive。
2. 单位：lux、lumen、candela、nit、EV；转换只在代理层进行。
3. 修饰：IES、光函数、软半径、源长度、色温、barn doors、channel mask。
4. mobility：static、stationary、movable。
5. 策略：shadow、indirect/specular 权重、volume、linking、更新频率、预算优先级。

### 6.4 GPU 表设计

```text
LightCommon {
    stable_slot,
    generation,
    kind,
    unit,
    mobility,
    flags,
    color_linear,
    intensity,
    importance,
    payload_index,
    channel_mask,
}

DirectionalPayload[]
PunctualPayload[]
AreaPayload[]
EnvironmentPayload[]
EmitterPayload[]
```

采用稳定 slot、墓碑和增量 dirty range；不因单灯删除移动整个表。空间索引按视图重建或增量更新，不能让 shader 遍历全部灯。

## 7. 真实逐像素输入：Surface/GBuffer 合同

### 7.1 必需的生产附件

P0 生产路径至少拥有以下语义：

| Attachment | 语义 | 用途 |
| --- | --- | --- |
| depth | device depth | 重建位置、遮挡、时域重投影 |
| position 或可逆重建信息 | world-space position | direct、GI、reflection、shadow receiver |
| normal | world-space shading normal | BRDF、可见性、历史拒绝 |
| material/base color | scene-linear material input | direct/GI/reflection |
| material/surface id | stable identity | material table、history、debug |
| coverage | 当前像素是否有有效 surface | 防止 clear/未覆盖像素进入 shading |
| velocity | motion vector | temporal reconstruction |

生产 profile 可以用 depth 重建 position、octa normal 和压缩 material，但语义必须保持一致。debug profile 可以保留显式 position，便于 readback 和故障定位。

### 7.2 GBuffer owner 规则

- opaque raster pass 是 GBuffer 的唯一 writer。
- 每次 frame/resize/device recovery 都必须明确创建、清理、导入和销毁所有附件。
- attachment format、sample count、usage、view dimension、bind group layout 必须由同一个 contract 生成。
- coverage 是 validity 的唯一来源；不能用“position 不为零”猜测像素有效性。
- composite 只能读取同一 `frame_revision` 的 GBuffer 和 HDR target。

### 7.3 禁止的伪像素路径

以下路径不能作为最终画面：

- 用最多 N 个 world-space samples 映射到全屏。
- 用 surface-id 索引 per-surface storage sample 以冒充逐像素 shading。
- 用固定 ambient、白色 mesh、identity camera 或零光源报告 direct 完成。
- 读取旧 frame 的 surface、history 或 bind group generation。

## 8. Direct Lighting 与材质

### 8.1 Direct provider

P0 使用 clustered/tiled candidate 加速，支持：

```text
Lambert diffuse
GGX specular
Fresnel
roughness / metallic
emission
visibility result
```

P1 扩展 LTC rect/disk、IES 和光函数；P2 扩展 many-light reservoir、emissive mesh 和更复杂 closure。

所有 direct 输出是：

```text
scene-linear radiance + optional variance + confidence + producer revision
```

### 8.2 MaterialIR 边界

MaterialIR 负责 surface closure 和 texture handles，不负责挑选 Light provider。未支持 lobe 必须明确 `Rejected` 或进入已声明的近似 profile；不得静默丢弃 transmission、clearcoat、anisotropy 等输入。

### 8.3 能量与单位

- 颜色在进入 shading 前转换为 scene-linear。
- 单位转换只发生一次。
- 环境、emission、GI、reflection 的空间和曝光合同一致。
- 任何 bias、clamp、firefly limit 都必须按 recipe 登记，并进入误差报告。

## 9. Shadow 系统

### 9.1 分层路线

1. `ConventionalShadow`：正确性基线，方向光 CSM，点/聚光使用明确的 projection 资源。
2. `CachedShadow`：static/stationary caster 的可复用缓存，按 caster、light、page revision 失效。
3. `VirtualShadowPage`：按 receiver feedback 请求页，页表、页池、dirty caster 和确定性分配。
4. `ContactShadow`：屏幕空间小尺度补偿，不承担远距离阴影正确性。
5. `TraceVisibility`：可选 provider，不作为首发硬依赖。

### 9.2 失效规则

以下变化必须使相关阴影资源失效：

```text
light transform/intensity/radius revision
caster transform/geometry/material alpha revision
receiver depth/clipmap region revision
quality/page-size/resolution revision
device generation
```

页池耗尽时按重要性执行单调降级：远处页减少 -> 软阴影降低 -> 次要灯关闭阴影 -> 仅保留主光；每一步写入 explain 和 telemetry。

## 10. GI 系统

GI 是多个 estimator 的组合，不是一个“GI 开关”。

### 10.1 Provider 分层

| Provider | 价值 | 适用档位 | 主要风险 |
| --- | --- | --- | --- |
| Probe/Brick | 稳定低频、屏外覆盖 | H1+ | 漏光、流式和边界 |
| Screen-space GI | 低成本细节和动态响应 | H2+ | 屏外缺失、历史拖影 |
| Software trace | 屏外几何与高频补偿 | H3 | 集显吞吐、BVH 更新 |
| Hardware trace | 更高质量 provider | 能力允许 | 平台碎片化 |
| Emissive/many-light | 动态发射体和复杂灯 | P2 | 候选、PDF、噪声 |

### 10.2 组合合同

每个 GI provider 输出：

```text
radiance
variance
normal/depth support
confidence
pdf or estimator metadata
scene/material/light revision
```

屏幕追踪与 probe 只能按可比较的 estimator 权重或 MIS 规则合成；环境项和 probe 不得同帧重复计入。缺失的 provider 必须由 planner 选择明确 fallback，而不是以零值伪装执行成功。

### 10.3 ReSTIR/Reservoir 边界

reservoir 只负责候选重采样和时空复用，不拥有 material、scene 或 visibility 权威。reservoir 必须携带稳定 surface identity、sample identity、权重、PDF、M、age 和 validity；几何不连续、材质 revision、camera cut 或历史过旧时必须拒绝复用。

## 11. Reflection 系统

从低到高的单调路径：

```text
environment split-sum
  -> probe reflection
  -> SSR
  -> planar reflection（特定表面）
  -> world/software trace
  -> hardware trace
```

SSR 必须带屏幕边界 fade、厚度、法线/深度拒绝、历史置信度和 fallback；不能把屏外区域拉伸成有效反射。粗糙度、Fresnel、多散射补偿和能量上限由统一 reflection contract 控制。

## 12. Temporal、降噪与历史

### 12.1 每个信号独立历史

Direct、GI、Reflection、Shadow contact 和 exposure 不共享一张“万能历史”。每个历史有独立：

```text
HistoryKey
Validity
Confidence
Age
Variance
ProducerRevision
```

### 12.2 重置条件

- camera cut、teleport、viewport/DRS 变化。
- light、material、geometry、probe、shadow page revision 跳变。
- device recovery、pipeline replacement、history allocation 失败。
- normal/depth/material identity 不连续。

### 12.3 降噪规则

使用可解释的时空重投影、方差估计、双边/法线引导和历史钳制。所有 bias 和 clamp 以 recipe 维度登记；不得用统一 clamp 隐藏某个 estimator 的偏差。

## 13. Radiance Planner 与质量系统

### 13.1 计划输入

```text
DeviceCapability
BackendFeatureSet
ViewFamily
SceneStats
MaterialStats
LightStats
MemoryPressure
GpuTimingHistory
UserQualityIntent
DeterminismMode
```

### 13.2 计划输出

```text
selected providers
pass graph
resolution/scales
light and shadow budgets
GI/reflection sample budgets
history policy
resource reservations
fallback chain
explain records
plan_revision
```

### 13.3 质量档

质量档不是 shader compile constant，而是计划输入。建议：

| 档位 | 目标 | GI | Reflection | 阴影 | 典型用途 |
| --- | --- | --- | --- | --- | --- |
| H1 | 稳定覆盖 | probe/brick | environment/probe | conventional 主光 | 集显/低功耗 |
| H2 | 实时主力 | probe + screen | SSR + probe | conventional/cached | 主流独显 |
| H3 | 高质量 | screen + software/hardware trace | SSR + trace | VSM/trace | 高端桌面 |
| H4 | 参考输出 | deterministic/path reference | reference | reference | 离线/验证 |

档位降级必须满足：更少采样、更低分辨率、更短历史、更小 page pool 或更低 provider 质量；不得因降档导致能量增加或使用不可验证的旧输入。

## 14. 性能、显存与扩展性

### 14.1 不承诺单一数字

“4096 灯”“4.3 ms”“60 FPS”只能作为 workload 假设，不能脱离场景当作产品承诺。正式报告必须包含：

```text
hardware / driver / backend
resolution / refresh / power mode
scene hash / triangle count / material count
light count / screen coverage / shadow casters
quality profile / DRS state
GPU P50/P95/P99
CPU prepare P50/P95/P99
VRAM peak / upload bytes / page misses
history rejection / shader misses / recovery count
visual error / energy error
```

### 14.2 预算账本

每个 pass 声明：

```text
reads
writes
queue
estimated cost
hard budget
memory reservation
async dependencies
fallback
telemetry key
```

预算超限的处理顺序：动态分辨率 -> provider 采样缩减 -> 历史复用策略 -> 次要 shadow/page -> 关闭非关键 recipe -> 计划拒绝。所有动作必须产生可解释原因。

### 14.3 资源策略

- 稳定表使用 slot + generation，避免每帧重排。
- frame transient 使用图生命周期管理，避免跨 frame 隐式持有。
- resize 和 device recovery 走同一资源重建路径。
- GBuffer/HDR/history 的格式和 usage 在 profile 中声明，不能由单个 pass 临时决定。
- CPU/GPU 上传使用 dirty range 和 revision cache；不因一个灯变化重传整张表。

## 15. 易用性与工具链

### 15.1 作者 API

```rust
app.add_plugins(LightingPlugin::new(LightingProfile::auto()));

lighting.add_light(
    Light::spot()
        .candela(1_500.0)
        .outer_angle_degrees(25.0)
        .shadow(ShadowIntent::High),
);

let report = lighting.explain(&scene);
```

作者 API 只表达意图；单位、范围、颜色空间和 profile 必须显式。默认值克制，非法输入返回结构化诊断。

### 15.2 必备 debug view

- light complexity / tile occupancy。
- shadow page ownership、miss、dirty reason。
- GBuffer position/normal/material/coverage。
- GI provider、confidence、variance、history age。
- reflection source 和 fallback 链。
- per-pass GPU time、budget、rejected reason。
- resource generation、revision、device recovery 状态。

### 15.3 Explain 示例

```text
recipe: WorldTraceGI
status: Rejected
reason: backend_missing
fallback: ProbeBrickGI -> ScreenGI
estimated_cost: 0.72ms
memory: 38MB
plan_revision: 1042
```

## 16. 扩展性与维护性

### 16.1 新增灯型施工单

新增灯型必须同时完成：

1. canonical intent、单位和校验。
2. stable payload 与 ABI layout hash。
3. direct sampler、PDF、visibility 适配。
4. shadow/GI/reflection 支持矩阵。
5. quality/budget 条目。
6. CPU oracle、GPU shader test、视觉金样、性能快照。
7. explain、import/export 和 debug view。

只增加一个 enum 或 shader 分支不能算完成。

### 16.2 单一真相

```text
unit conversion      -> LightSceneProxy
light table ownership -> LightScene
ABI layout            -> architecture contract/codegen
pass budget           -> RadiancePlanner
shadow page budget    -> ShadowProvider
history validity      -> signal owner
display transform     -> OutputScene
```

### 16.3 版本与迁移

契约主版本变化允许破坏性更新，但必须：

- 更新 schema digest 和 layout hash。
- 提供一次性迁移器或明确删除旧数据的命令。
- 同步更新 CPU oracle、shader tests、golden images 和 replay。
- 在 CI 中证明旧 API 零生产引用。

## 17. 当前仓库状态与未闭合边界

以下是基于当前工作树的事实记录，不是方案目标：

| 位置 | 当前状态 | v17 退出条件 |
| --- | --- | --- |
| `pkg/prism_render_app/src/frame.rs` | 仍有 `compile_error!`，阻止把 per-surface storage sample 当作真实屏幕 composite 输入 | 删除该门禁前，必须接通真实 GBuffer/HDR producer 和 bind group |
| `pkg/prism_render_app/src/target.rs` | 已有 position/normal/albedo 纹理，当前共享 `Rgba16Float` | 与 composite contract、shader ABI、resize/recovery 统一 |
| `pkg/prism_render_app/src/lighting_gpu.rs` | 已有 light table、candidate、composite 相关结构和准备逻辑 | 明确 target-specific owner、缓存、销毁和 device generation |
| raster graph | MRT attachment 尚未形成完整的 opaque writer 链 | 真实 mesh 写入 GBuffer，并清理 coverage/未覆盖像素 |
| surface validity | position/normal/albedo 之外仍需 surface-id 与 coverage 语义 | coverage 成为有效像素唯一来源 |
| direct output | 现有 per-surface 输出不能替代逐像素 direct | 从 GBuffer position/normal/albedo 读取并写 HDR |
| recipe backend | 只有有真实执行 backend、graph、readback 的 recipe 才能准入 | registry、plan、execute、evidence 保持一致 |
| Bevy 旧栈 | 仍存在大量 `prism_render_scene` 依赖 | 后续单独迁移，不能用删 manifest 伪装完成 |

## 18. 破坏性迁移路线

| 阶段 | 内容 | 退出标准 |
| --- | --- | --- |
| M0 | owner、contract、ABI、revision、plan、diagnostics | layout hash、边界检查、explain 通过 |
| M1 | depth/GBuffer/HDR producer、MRT、coverage、真实 bind group | opaque direct + HDR readback 通过 |
| M2 | light table、cluster/tile、conventional shadow、MaterialIR 受限闭环 | direct/shadow 金样和 recovery 通过 |
| M3 | probe/brick、screen GI、独立 GI history | 室内/室外/动态物 GI 金样通过 |
| M4 | SSR/probe reflection、时域重建、DRS | reflection fallback 和接缝测试通过 |
| M5 | VSM、many-light、emissive sampling、自动质量 | page/budget/quality matrix 通过 |
| M6 | software trace、可选 hardware trace、离线 reference | capability、replay、readback 对拍通过 |
| M7 | 删除旧 registry、Spine、Bevy lighting adapter | 零生产引用、迁移报告、CI 通过 |

M1 是不可跳过的核心垂直切片。没有 M1，继续增加 GI、VSM 或 many-light 只会扩大数据孤岛。

## 19. 验收矩阵

### 19.1 功能

- directional、point、spot 的 direct 与 shadow 正确性。
- static/stationary/movable 的变化、缓存和失效语义。
- position、normal、material、surface-id、coverage 的逐像素一致性。
- HDR readback 与 display output 的空间、曝光和颜色一致性。
- GI provider 之间的 fallback、confidence、history reset。
- SSR 屏外 fade、probe fallback、粗糙度单调性。
- resize、device loss、pipeline replacement、generation mismatch 后可恢复。

### 19.2 视觉与物理

- PBR opaque 基线场景。
- 室内间接光、室外方向光、动态物体、镜面粗糙度阶梯。
- 大灯量和高重叠区域。
- probe 边界、screen-space 缺失、shadow page miss。
- 能量误差、曝光稳定性、时域拖影和闪烁。

### 19.3 性能

每个场景和档位记录 P50/P95/P99，不只记录平均值：

```text
GPU critical path
CPU prepare / graph record
VRAM peak
upload bytes
shadow page allocation/miss
GI candidate count
history rejection
shader/pipeline miss
DRS changes
visual error
```

### 19.4 证据包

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
AOV/debug views
replay seed
```

## 20. 完成定义

只有以下条件全部满足，才能将系统称为“完成”，而不是“设计完成”：

1. 默认生产路径使用真实 surface、view、material、light、visibility 和 HDR target。
2. Direct、Shadow、GI、Reflection 至少各有一个真实 provider 和可读回证据。
3. 所有 provider 的预算、历史、失效、恢复和拒绝原因可观测。
4. 质量档降级单调，不增加能量，不读取 stale input。
5. GPU readback、视觉金样、P50/P95/P99、VRAM 和 recovery CI 通过。
6. 旧生产路径、Spine 白色管线和 Bevy lighting 兼容层达到删除门并被移除。

## 附录 A：最小状态机

```text
Absent
  -> Planned
  -> Prepared
  -> Recorded
  -> Submitted
  -> Executed
  -> ReadbackVerified

任何阶段都可能进入：
  Rejected(reason)
  Degraded(reason, fallback)
  Invalidated(effect)
  Recovering(generation)
```

`Executed` 不等于 `ReadbackVerified`；没有读回或视觉证据，不能升级完成状态。

## 附录 B：首个实现切片的严格边界

首个切片只做：

```text
opaque mesh
depth
position/normal/albedo/surface-id/coverage
directional + point + spot canonical light
one direct provider
one conventional shadow provider
scene-linear Rgba16Float HDR
exposure/display transform
GPU readback
```

首个切片不做：

```text
VSM
ReSTIR GI
world trace
emissive mesh sampling
hardware RT
hair/water/volume
offline renderer
```

这样可以先证明“真实光照系统存在”，再扩展“顶级次时代效果”。

## 附录 C：参考资料边界

外部产品资料只用于学习公开工程模式，不构成 Prism 的实现、兼容性或性能承诺：

- Epic Games：Lumen、Virtual Shadow Maps、Nanite 公开文档。
- Unity：HDRP、Adaptive Probe Volumes、Probe Volume 公开文档。
- NVIDIA：RTXDI/ReSTIR 公开论文与技术资料。

任何外部方案进入 Prism 前，都必须重新经过：contract 定义、Rust/WGSL ABI、capability gating、CPU oracle、GPU readback、视觉金样、预算和恢复测试。
