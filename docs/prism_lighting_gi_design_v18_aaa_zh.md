# Prism 次时代 AAA 光照 / GI 系统设计 v18

> 版本：v18.0
> 日期：2026-10-21
> 状态：生产架构基线、破坏性升级方案与验收合同；不是当前代码全部完成声明。
> 范围：Light、Direct、Shadow、GI、Reflection、Temporal、Quality、Diagnostics 与 HDR 输出。
> 兼容策略：允许破坏性更新；旧 Light API、旧 lighting registry、Spine 白色管线和 Bevy lighting adapter 进入删除门。

## 0. 执行结论

Prism 缺少的不是一个孤立的 `LightPlugin`，而是一条真正从场景数据产生最终像素的统一辐射生产链：

```text
Authoring / Import / Runtime Command
  -> Canonical Scene
  -> GPU Scene / Residency
  -> Per-view Radiance Plan
  -> Depth + Opaque Surface/GBuffer
  -> Visibility / Direct / GI / Reflection
  -> Temporal Reconstruction / Denoise
  -> Scene-linear HDR Target
  -> Exposure / Display Transform / Present
  -> Readback / Telemetry / Replay Evidence
```

v18 的核心判断：

1. **Light 是输入域，不是最终画面。** 灯表、灯型枚举和 shader 分支本身不能证明系统完成。
2. **GBuffer/HDR producer 是生产闭环的硬边界。** 只有真实 opaque raster 写入 surface，再由 provider 读取并写入 HDR target，才算逐像素光照。
3. **Direct、Shadow、GI、Reflection 必须独立 provider，统一计划、预算、资源代际、历史和证据。**
4. **所有质量档必须单调降级。** 降级只能减少分辨率、采样、更新频率、页池或 provider 质量，不能读取旧资源或增加能量。
5. **性能必须以场景、设备、后端、分辨率和质量档为条件。** “支持 4096 灯”或“4.3 ms”不能脱离 workload 作为承诺。
6. **`Executed` 不等于完成。** 没有 HDR readback、视觉金样、恢复测试和 P50/P95/P99 证据，只能标记为设计或实现中。

## 1. v18 相对既有方案的升级

| 领域 | 既有方案 | v18 定案 |
| --- | --- | --- |
| 灯系统 | 灯型、单位、mobility、预算 | Light Intent、Light Scene、candidate、shadow、emitter 分层，单一 owner |
| 像素链 | 强调逐像素与验收 | 固定 surface contract、五路 P0 GBuffer、target-specific bind group、真实 MRT producer |
| GI | probe、screen、software trace、many-light | estimator 独立输出，按置信度/估计器合同组合，不允许零值伪成功 |
| 阴影 | VSM、CSM、PCSS 路线 | conventional 正确性基线，VSM 按能力和预算准入 |
| 性能 | 目标档位和场景矩阵 | 预算编译进 `RadiancePlan`，超预算触发可解释、单调降级 |
| 维护 | 契约、ABI、layout hash | Rust contract 单源、generation、schema digest、删除门和证据包 |
| 迁移 | 兼容旧路径 | 允许破坏性更新，旧 API 以零生产引用作为删除条件 |

## 2. 目标、非目标与交付边界

### 2.1 产品目标

- PBR opaque 真实像素链：mesh -> surface -> direct/shadow -> scene-linear HDR。
- Directional、point、spot、rect/disk、sky/environment、emissive surface 的统一表达。
- Conventional shadow 作为正确性基线；cached shadow、virtual shadow page 和 trace visibility 按能力准入。
- Probe/brick、screen-space、software trace、hardware trace 的分层 GI。
- Environment、probe、SSR、planar、trace reflection 的置信度合成。
- 质量档、动态分辨率、灯候选、阴影页、GI 采样、历史和显存压力的联合控制。
- 统一 debug view、explain、AOV、capture、replay、readback 和性能报告。
- 为透明、毛发、皮肤、水、体积、NPR 和离线路径保留契约扩展点，但不把它们伪装成 P0 完成能力。

### 2.2 首发生产基线 P0

```text
opaque mesh
  -> depth
  -> world position / normal / albedo / surface-id / coverage
  -> direct provider
  -> conventional shadow provider
  -> scene-linear Rgba16Float HDR target
  -> exposure / display transform / present
  -> GPU readback and recovery evidence
```

P0 首发灯型为 directional、point、spot；P0 不要求 VSM、ReSTIR、world trace、emissive mesh sampling、hardware RT、毛发、水、体积或离线路径。

### 2.3 非目标

- 不把玩法、网络、物理、资产 Cook、世界编辑器或项目管理写入光照核心。
- 不复制商业引擎源码、私有 shader 或受限制实现。
- 不把 bindless、mesh shader、work graph、hardware RT 作为 WebGPU-first 硬依赖。
- 不把 recipe 注册、shader 片段或 pipeline 创建当作完成证据。
- 不在没有匹配 workload 的情况下承诺对其他商业引擎的绝对性能领先。

## 3. 产品级硬原则

### 3.1 权威域

| 权威域 | 唯一 owner | 负责内容 |
| --- | --- | --- |
| `GeometryScene` | geometry scene | mesh、instance、bounds、velocity、occlusion identity |
| `SurfaceScene` | material scene | MaterialIR、纹理、normal、closure、emission |
| `LightScene` | lighting architecture | LightIntent、单位、mobility、linking、revision |
| `EmitterScene` | emitter provider | emissive triangle、面积、PDF、radiance |
| `VisibilityScene` | shadow/trace provider | depth、shadow、trace acceleration、visibility history |
| `RadianceScene` | GI provider | probe/brick/cache、residency、scenario、更新队列 |
| `ViewScene` | view owner | camera、jitter、viewport、exposure、view family |
| `PlanScene` | planner | capability、quality、budget、provider、pass graph |
| `OutputScene` | output owner | HDR target、AOV、display transform、capture |
| `EvidenceScene` | diagnostics | plan、telemetry、readback、replay、benchmark |

任何模块都不能隐式拥有两个权威域。ECS、编辑器、导入器和脚本只能提交 canonical mutation 或 adapter command，不能直接写 GPU buffer。

### 3.2 九条不可违反的规则

1. `CanonicalScene` 是 CPU 语义权威；GPU Scene 只负责资源化、驻留和提交。
2. `RadiancePlanner` 是每视图 provider、质量、预算、历史和降级的唯一决策入口。
3. Opaque surface 只能有一个最终 HDR color owner。
4. 每个最终颜色都必须能追溯到真实 position、normal、material、view、light/visibility 和 target。
5. 缺少必要资源必须返回结构化 `Rejected`；不能清零后报告成功，不能读 stale generation。
6. Direct、GI、Reflection 各自拥有 estimator、history、variance 和 invalidation key。
7. provider 内部统一使用 scene-linear radiance；曝光只在 output boundary 发生一次。
8. 降级必须写入 immutable `RadiancePlan` 和 telemetry，不能在 pass 内偷偷改常量。
9. 性能结论必须绑定 hardware、driver、backend、resolution、scene、quality 和 power mode。

## 4. 总体执行架构

### 4.1 唯一数据流

```text
Command / Import
  -> Canonical mutation + ChangeJournal
  -> SceneDelta
  -> GPU reconcile + residency transaction
  -> Capability / Quality / Budget planning
  -> Depth and opaque MRT
  -> Candidate / visibility preparation
  -> Direct / GI / Reflection providers
  -> Temporal reconstruction / denoise
  -> HDR composite
  -> Exposure / display / present / capture
```

同一 `plan_revision` 内的 pass 只能读取 frozen input。资源、能力或质量变化必须生成新的 plan revision，不能在执行阶段隐式切换 provider。

### 4.2 crate 边界

```text
prism_render_architecture
  Light IR / handles / epochs / ABI / contracts / diagnostics

prism_render_scene
  ECS adapter / extraction / view adapter / scene change publication

prism_render_app
  render lifecycle / target ownership / frame graph / submission / recovery

prism_render_shading
  BRDF / material evaluation / radiance semantics / CPU oracle

prism_render_driver_*
  device capability / queue / timestamp / trace / recovery

lighting internal module
  packed tables / dirty upload / stable slots / candidate preparation
```

## 5. 核心状态与版本合同

### 5.1 资源身份

长期资源和 frame-scoped binding 至少携带：

```text
handle
generation
resource_revision
plan_revision
schema_digest
```

历史资源额外携带 resolution、jitter、camera cut epoch、scene epoch、material epoch、producer、validity、confidence 和 age。

### 5.2 执行状态机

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
  Recovering(device_generation)
```

`Executed` 只表示命令已提交或完成，不代表像素正确。只有 `ReadbackVerified`、视觉金样和性能证据齐全，才能提升能力状态。

### 5.3 最小输出合同

所有 radiance 输出必须声明：

```text
target
space = scene_linear_radiance
producer
resource_generation
plan_revision
validity
confidence
variance
```

## 6. Light 系统

### 6.1 三层数据流

```text
Author Light Intent
  -> LightSceneProxy
  -> validated CanonicalLight
  -> stable GPU table / SoA arrays / spatial index
  -> clustered or tiled candidate list
  -> direct / shadow / GI / emitter consumers
```

作者层表达意图；代理层完成单位、范围、颜色空间、负值、mobility、linking 和来源校验；GPU 层只消费验证后的记录。

### 6.2 灯型矩阵

| 灯型 | Direct | Shadow | GI / Emitter | 级别 |
| --- | --- | --- | --- | --- |
| Directional | exact | conventional / CSM，后续 VSM | environment 关联 | P0 |
| Point | clustered | cube / conventional | 可选 emitter | P0 |
| Spot | clustered | perspective / conventional | 可选 emitter | P0 |
| Rect | LTC / importance | provider-specific | emitter sampling | P1 |
| Disk | LTC / importance | provider-specific | emitter sampling | P1 |
| Sphere / Capsule | bounded approximation | contact / trace | emitter sampling | P2 |
| Sky / Environment | miss / IBL | 非 punctual shadow | world radiance | P0 |
| Emissive mesh | material emission | 不复制成 analytic light | many-light / GI | P2 |

“支持”必须分别证明 direct、shadow、GI、reflection、材质、平台和 quality profile；增加 enum 不算支持。

### 6.3 GPU 表与稳定 slot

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

采用稳定 slot、墓碑和增量 dirty range。删除一个灯不能导致整张 GPU 表重排；shader 不能遍历全灯，必须读取视图相关 candidate list。

## 7. Material、Surface 与 GBuffer 合同

### 7.1 MaterialIR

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

MaterialIR 负责 surface closure 和 texture handles，不负责选择 Light、Shadow 或 GI provider。未支持 lobe 必须显式 `Rejected` 或进入声明过的近似 profile。

### 7.2 P0 五路 GBuffer

| Attachment | 格式 | 语义 | 必需用途 |
| --- | --- | --- | --- |
| position | `Rgba32Float` | world-space position | direct、GI、reflection、shadow receiver |
| normal | `Rgba16Float` | world-space shading normal | BRDF、visibility、history reject |
| albedo | `Rgba16Float` | scene-linear material/albedo | direct、GI、debug |
| surface-id | `R32Uint` | stable surface identity | material table、history、debug |
| coverage | `R8Unorm` | 当前像素是否被有效 opaque surface 覆盖 | composite validity |
| depth | project depth format | device depth | occlusion、position reconstruction、temporal |

`position` 使用 `Rgba32Float` 是 P0 debug/readback 选择；后续可以新增 depth reconstruction profile，但不能改变语义或让不同 pass 私自决定格式。

### 7.3 GBuffer owner 规则

- opaque raster pass 是 GBuffer 的唯一 writer。
- clear pass 必须清理五路 GBuffer 与 depth；未覆盖像素的 coverage 必须为零。
- 每次 frame、resize、device recovery 都必须明确创建、导入、绑定和销毁所有 attachment。
- attachment format、usage、sample count、view dimension 和 bind group layout 必须来自同一 contract。
- coverage 是像素有效性的唯一来源；不能用“position 不为零”猜测有效性。
- composite 只能读取同一 frame revision 的 GBuffer、direct/GI output 和 HDR target。

### 7.4 禁止的伪像素路径

- 用有限数量 world-space surface sample 映射到全屏。
- 用 surface-id 索引 per-surface storage sample 以冒充逐像素 shading。
- 用固定 ambient、白色 mesh、identity camera 或零光源报告 direct 完成。
- 把 static composite group 当作 target-specific group。
- 在 frame graph 录制期间临时创建 bind group。
- 读取上一帧的 surface、history 或 bind group generation。

## 8. Direct 与 Shadow

### 8.1 P0 direct provider

P0 使用 clustered/tiled candidate，至少支持：

```text
Lambert diffuse
GGX specular
Fresnel
roughness / metallic
emission
visibility result
```

direct provider 从真实 GBuffer 读取 surface，使用 view/light/material binding，写入 scene-linear HDR 或受 contract 约束的 direct intermediate。

P1 扩展 LTC rect/disk、IES、光函数、soft radius；P2 扩展 many-light reservoir、emissive mesh sampling 和复杂 closure。

### 8.2 Shadow provider

1. `ConventionalShadow`：方向光 CSM，点/聚光明确 projection 资源；P0 正确性基线。
2. `CachedShadow`：static/stationary caster 复用，按 caster/light/page revision 失效。
3. `VirtualShadowPage`：receiver feedback、页表、页池、dirty caster 和确定性分配。
4. `ContactShadow`：屏幕空间小尺度补偿，不承担远距离正确性。
5. `TraceVisibility`：可选 provider，不作为 WebGPU-first 首发硬依赖。

以下变化必须使相关 shadow resource 失效：

```text
light transform / intensity / radius revision
caster transform / geometry / alpha revision
receiver depth / clipmap region revision
quality / page-size / resolution revision
device generation
```

页池耗尽时按重要性降级：远处页减少 -> 软阴影降低 -> 次要灯关闭 shadow -> 仅保留主光；每一步写入 explain 和 telemetry。

## 9. GI、Reflection 与 Temporal

### 9.1 GI provider

| Provider | 价值 | 级别 | 风险 |
| --- | --- | --- | --- |
| Probe / Brick | 稳定低频、屏外覆盖 | H1+ | 漏光、流式、边界 |
| Screen-space GI | 低成本细节、动态响应 | H2+ | 屏外缺失、历史拖影 |
| Software trace | 屏外几何与高频补偿 | H3 | BVH 更新、集显吞吐 |
| Hardware trace | 高质量可选 provider | 能力允许 | 平台碎片化 |
| Emissive / many-light | 动态发射体和复杂灯 | P2 | 候选、PDF、噪声 |

每个 GI provider 必须输出 `radiance`、`variance`、`normal/depth support`、`confidence`、`pdf or estimator metadata`、scene/material/light revision 和 producer。screen-space、probe、trace 只能按合同权重或 MIS 规则合成。

ReSTIR 只负责候选重采样和时空复用，不拥有 material、scene 或 visibility 权威。reservoir 必须携带 surface identity、sample identity、权重、PDF、M、age 和 validity。

### 9.2 Reflection 单调路径

```text
environment split-sum
  -> probe reflection
  -> SSR
  -> planar reflection
  -> software trace
  -> hardware trace
```

SSR 必须有屏幕边界 fade、厚度、法线/深度拒绝、历史置信度和 fallback；不能把屏外区域拉伸成有效反射。

### 9.3 独立历史

Direct、GI、Reflection、contact shadow 和 exposure 不共享万能 history。每个信号独立保存 `HistoryKey`、`Validity`、`Confidence`、`Age`、`Variance` 和 `ProducerRevision`。camera cut、teleport、viewport/DRS、场景 revision、device recovery、pipeline replacement 和 identity discontinuity 触发对应 history reset。

## 10. Radiance Planner、质量与预算

### 10.1 Planner 输入与输出

```text
inputs:
  DeviceCapability, BackendFeatureSet, ViewFamily
  SceneStats, MaterialStats, LightStats
  MemoryPressure, GpuTimingHistory
  UserQualityIntent, DeterminismMode, CapturePolicy

outputs:
  plan_revision, surface_path, selected_providers
  pass_graph, cluster/tile resolution
  light/shadow/GI/reflection budgets
  history policy, resource reservations
  fallback chain, degradation reasons
```

计划必须不可变。重新规划必须生成新的 `plan_revision`，使旧提交和旧临时资源失效。

### 10.2 质量档

| 档位 | GI | Reflection | Shadow | 典型用途 |
| --- | --- | --- | --- | --- |
| H1 | probe/brick | environment/probe | conventional 主光 | 集显、低功耗 |
| H2 | probe + screen | SSR + probe | conventional/cached | 主流独显 |
| H3 | screen + software/hardware trace | SSR + trace | VSM/trace | 高端桌面 |
| H4 | deterministic/reference | reference | reference | 离线、验证 |

降级顺序固定为：动态分辨率 -> provider 采样缩减 -> history 复用策略 -> 次要 shadow/page -> 非关键 recipe -> 计划拒绝。

### 10.3 预算账本

每个 pass 声明 `reads`、`writes`、`queue`、`estimated_cost`、`hard_budget`、`memory_reservation`、`async_dependencies`、`fallback` 和 `telemetry_key`。

正式报告记录 GPU/CPU P50/P95/P99、VRAM 峰值、上传字节、candidate 数、shadow page miss、GI sample/ray 数、history rejection、shader/pipeline miss、DRS 事件、视觉误差和能量误差。

## 11. 易用性、扩展性与维护性

### 11.1 作者 API

作者 API 只表达意图：

```rust
lighting.add_light(
    Light::spot()
        .candela(1_500.0)
        .outer_angle_degrees(25.0)
        .shadow(ShadowIntent::High),
);
```

单位、颜色空间、范围和 profile 必须显式；非法输入返回结构化诊断，默认值不能用隐式 ambient 掩盖缺失 provider。

### 11.2 必备 debug view

- light complexity、tile occupancy、candidate overflow。
- shadow page ownership、miss、dirty reason、fallback。
- position、normal、albedo、surface-id、coverage、depth。
- GI provider、confidence、variance、history age。
- reflection source、screen fade 和 fallback chain。
- per-pass GPU time、budget、rejected reason。
- resource generation、revision、device recovery 状态。

### 11.3 新增灯型准入

必须同时完成 canonical intent、单位校验、stable payload、ABI layout hash、direct sampler、PDF、visibility 适配、shadow/GI/reflection/material 矩阵、quality/budget/fallback、CPU oracle、GPU test、视觉金样、readback、性能快照、debug view、capture/replay 和 recovery 测试。只增加 enum、shader 分支或 registry entry 不能算完成。

### 11.4 版本与破坏性迁移

- 更新 schema digest、layout hash 和 replay version。
- 提供一次性迁移器，或明确删除旧数据和旧 API 的命令。
- 同步更新 CPU oracle、shader tests、golden images、readback 和 replay。
- CI 证明旧 API、旧 registry、Spine 白色管线和 Bevy lighting adapter 无生产引用。
- 禁止保留默认启用且无法删除的兼容层。

## 12. 当前仓库实现状态

以下是 2026-10-21 当前工作树的代码事实，不是本设计文档的完成声明。工作树包含大量并行改动，状态以源码和当前 diff 为准。

| 区域 | 当前事实 | 判定 |
| --- | --- | --- |
| `pkg/prism_render_app/src/target.rs` | 已加入 HDR target、position、normal、albedo、surface-id、coverage、depth 的成套纹理创建、resize、destroy、访问器和空设备生命周期测试；position=`Rgba32Float`，normal/albedo=`Rgba16Float`，surface-id=`R32Uint`，coverage=`R8Unorm` | 结构已实现，仍需真实 GPU readback 闭合 |
| `pkg/prism_render_app/src/lighting_gpu.rs` | 已有 composite target contract、五路 GBuffer/HDR binding、8x8 dispatch 和按 target view/extent/bundle generation 缓存的 group-1 | 已接线，仍需跨后端销毁/recovery 与 GPU readback 证据 |
| `pkg/prism_render_app/src/frame.rs` | 已移除 `compile_error!`；clear、opaque MRT、direct/GI dispatch、target-specific composite 和后续透明/风格/custom phase 已接入 | Rust/graph 检查通过，仍需运行时 readback |
| `pkg/prism_render_app/src/systems.rs` | 窗口路径传递 lighting owner/plan，由每个窗口 target 创建 target-aware pass；offscreen 路径在 target 确定后创建对应 pass | 已接线，仍需 resize/recovery GPU 验证 |
| `pkg/prism_render_app/src/forward_lit.rs` | 已升级为五路 MRT：position、normal、albedo、surface-id、coverage；material ABI 携带 stable surface-id | Rust/基础 shader ABI 检查通过，仍需真实 opaque draw readback |
| direct/GI output | 现有 per-surface storage output 可作为中间诊断或 estimator 输入，但不能替代逐像素 HDR shading | 未准入最终画面 |
| Light table / candidate | 已有方向光、点/聚光、面积灯和候选准备结构 | 需由真实 GBuffer surface 和 HDR target 消费后提升完成度 |
| Bevy 旧栈 | `prism_render_scene` 等仍有大量旧依赖和并行迁移改动 | 后续迁移，不能删 manifest 伪装退场 |

正确解读：target 资源和 graph 接线已存在不等于 GPU 像素正确；必须继续通过真实 opaque draw、HDR readback、resize/recovery 和视觉金样。

## 13. 破坏性升级路线

| 阶段 | 交付内容 | 退出门 |
| --- | --- | --- |
| M0 | owner、contract、ABI、revision、diagnostics、layout hash | contract 边界和 explain 通过 |
| M1 | depth/GBuffer/HDR producer、五路 MRT、coverage、target-aware bind group | opaque direct + HDR readback + resize/recovery 通过 |
| M2 | canonical Light、stable GPU table、cluster/tile、MaterialIR、conventional shadow | directional/point/spot 金样和 P95 通过 |
| M3 | probe/brick、screen GI、独立 GI history、confidence 合成 | 室内/室外/动态物 GI 金样与 fallback 通过 |
| M4 | SSR/probe reflection、temporal reconstruction、DRS | 屏外 fade、粗糙度单调性、接缝和 DRS 通过 |
| M5 | cached/VSM、many-light、emissive sampling、自动质量 | page/memory/budget/quality matrix 通过 |
| M6 | software trace、可选 hardware trace、reference path | capability、replay、readback 对拍通过 |
| M7 | 删除旧 registry、Spine、Bevy adapter 和旧 API | 零生产引用、迁移报告、CI 删除门通过 |

M1 不可跳过。没有 M1，继续增加 GI、VSM 或 many-light 只会扩张互不相容的数据岛。

## 14. 验收矩阵

### 14.1 功能

- directional、point、spot direct 与 conventional shadow。
- static/stationary/movable 的变化、缓存和失效。
- position、normal、albedo、surface-id、coverage 逐像素一致性。
- HDR readback、曝光、display transform 和颜色空间一致性。
- target resize、device loss、pipeline replacement、generation mismatch 恢复。
- GI provider fallback、confidence、history reset。
- SSR 屏外 fade、probe fallback、粗糙度单调性。

### 14.2 视觉与物理

- PBR opaque 基线、室内间接光、室外方向光、动态物、镜面粗糙度阶梯。
- 大灯量、高重叠区域、阴影页 miss、probe 边界和屏幕空间缺失。
- 能量误差、曝光稳定性、时域拖影、闪烁、漏光和 firefly。

### 14.3 证据包

```text
scene_hash
plan_revision
light/material/geometry revision
device/backend/capability
quality profile
frame plan
telemetry
HDR target readback
AOV and debug views
replay seed
shader ABI digest
```

## 15. 完成定义与删除门

只有以下条件全部满足，才能称为“完成”：

1. 默认生产路径使用真实 surface、view、material、light、visibility 和 HDR target。
2. Direct、Shadow、GI、Reflection 至少各有一个真实 provider 和可读回证据；未准入能力必须明确标记，不能伪装完成。
3. 所有 provider 的预算、历史、失效、恢复、拒绝和降级原因可观测。
4. 质量档降级单调，不增加能量，不读取 stale input。
5. GPU readback、视觉金样、P50/P95/P99、VRAM 和 recovery CI 通过。
6. 旧生产路径、Spine 白色管线、旧 registry 和 Bevy lighting adapter 达到删除门并被移除。

删除门的机械检查：

```text
rg confirms zero production references to old Light API
rg confirms zero production references to old lighting registry
rg confirms zero Spine white-pipeline path
rg confirms zero Bevy lighting adapter path
new contract ABI digest is used by CPU and GPU tests
golden image, readback fixture and replay version migrated
CI passes with old modules physically absent
```

## 16. 参考产品与使用边界

只吸收公开、可验证的工程模式：

- Epic Games：Lumen 的动态 GI/反射分层、Virtual Shadow Maps 的页化阴影。
- Unity HDRP：Adaptive Probe Volumes 对 probe brick、流式和场景几何密度的组织方式。
- NVIDIA RTXDI / ReSTIR：many-light 候选、reservoir、时空复用和 estimator 边界。
- AMD GPUOpen：实时 GI、射线和时域重建的公开技术资料。

外部产品不构成 Prism 的实现、兼容性或性能承诺。任何模式进入 Prism 前，都必须重新经过 Rust/WGSL contract、capability gating、CPU oracle、GPU readback、视觉金样、预算、恢复和 replay 验证。

## 附录 A：首个实现切片

必须包含：

```text
opaque mesh
depth
position / normal / albedo / surface-id / coverage
directional + point + spot canonical light
cluster/tile candidate
one direct provider
one conventional shadow provider
scene-linear Rgba16Float HDR
exposure / display transform
GPU readback
resize / device recovery
```

明确不包含：

```text
VSM
ReSTIR GI
world trace
emissive mesh sampling
hardware RT
hair / water / volume
offline renderer
ML denoise
```

## 附录 B：完成证据等级

| 等级 | 含义 | 允许表述 |
| --- | --- | --- |
| D0 | 设计和契约存在 | 设计完成 |
| D1 | CPU 准备或资源创建存在 | 实现中 |
| D2 | GPU 命令可记录且有基础测试 | 可执行切片 |
| D3 | 真实 GPU readback 与 recovery 通过 | 已验证切片 |
| D4 | 视觉金样、性能分位和跨后端证据齐全 | 生产准入 |

禁止把 D0、D1 或 D2 写成“AAA 已完成”。

## 附录 C：外部参考资料

- Epic Games，Unreal Engine Documentation：Lumen Global Illumination and Reflections。
- Epic Games，Unreal Engine Documentation：Virtual Shadow Maps。
- Unity Documentation：HDRP Adaptive Probe Volumes。
- NVIDIA，RTXDI / ReSTIR Direct Illumination 公开技术资料。
- AMD GPUOpen，实时全局光照与射线相关公开技术资料。
