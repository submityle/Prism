# Prism 原生照明系统 v13：产品架构、性能与落地规格

> 整理日期：2026-10-21；源码静态核对：2026-10-20
> 状态：目标架构与验收规格；不是功能完成声明。
> 范围：Prism 实时渲染、编辑器视口、离屏/HDR capture 与可选 reference renderer。
> 变更策略：允许破坏性 API/ABI 更新；不承诺旧 Light API、旧 registry 或 Bevy lighting 兼容。
> 阅读口径：未标为源码核对或验证记录的内容均是设计要求；接口示例不是现有 API 承诺。
> 本次交付：设计文档；不修改运行时代码，不将预算示例、产品参考或施工单视为已实现能力。

## 阅读导航

- §0–3：设计结论、相对原方案的变化、产品参考与唯一数据流。
- §4–8：作者 API、物理量、GPU 生命周期、planner、各光照信号和 HDR 像素链。
- §9–11：性能/显存预算、自动质量、易用性、扩展及维护规则。
- §12–15：破坏性迁移、发布验收、当前源码证据及冻结决策。
- 附录 A–G：接口边界、关联文档、逐字段失效表、最小垂直切片施工单、优化准入清单、发布证据包和光照计算基线。

## 0. 摘要与决策

Prism 要建设的不是一个孤立的 `LightPlugin`，而是从作者输入到最终显示像素、并能解释其质量和成本的完整照明产品：

```text
Authoring / Import / Runtime Commands
        ↓ validate, normalize, journal
Canonical Scene Domains
  Light | Emitter | Environment | Geometry | Material | View
        ↓ immutable snapshot + revisions + delta
GPU Scene Reconcile
  stable identity | dirty ranges | residency | submission proof
        ↓ per-view planning
Lighting Work Graph
  direct → visibility/shadow → diffuse GI → reflection
        ↓ signal-specific reconstruction
Scene-linear HDR composition
        ↓ exposure → output transform
Present / HDR capture / EXR
        ↓
Explain + telemetry + replay + benchmark evidence
```

### 0.1 不能妥协的架构决策

1. `CanonicalLightingScene` 是光照语义的唯一 CPU 权威；render-scene 与 render-app 不得保留互相独立、都声称权威的 Light registry。
2. `GpuScene` 是 GPU slot、generation、资源生命周期、上传事务、设备代际和提交确认的唯一权威。
3. 每视图 `LightingPlanner` 是 provider 选择、质量档、预算审批、失效策略和可解释降级的唯一入口。
4. Direct、Shadow、GI、Reflection、Environment、Emitter、Material 分域拥有；共享 identity/revision/capability/budget，不共享无定义的 estimator、PDF、visibility、history 或物理量。
5. Execute 只执行不可变 plan：不能临时扩大预算、换算法、创建作者级光源或静默 fallback。
6. 所有 rejection、miss、stale、overflow、缺页、降级和恢复结果都有结构化 reason、资源归属和可重放上下文。
7. 产品运行时最终不依赖 `bevy_*`。迁移期适配器只可单向导入，具备删除条件；不得成为长期兼容层。
8. “AAA”“实时”“高性能”不是实现状态。产品声明必须绑定硬件、内容、分辨率、profile、测量工具、误差阈值与 P50/P95/P99 数据。

### 0.2 v13 相对 v12 的收敛

v12 定义了完整域模型、provider 与验收框架；v13 将其收敛为一份产品落地合同：按阶段固定唯一 owner、首发功能边界、预算决策顺序、作者工作流和硬性退出门。v12 保留为历史详细设计，v13 为后续实现、评审与产品准入的主入口。

### 0.3 相对用户原 v3.1 的关键升级

保留原方案的物理单位、增量场景、预算准入、分层 GI、信号独立历史与金样验收；修正以下会影响工程正确性的承诺：

| 原 v3.1 表述 | v13 决策 | 原因与验收影响 |
| --- | --- | --- |
| 软件 RT 是所有档位主力 | 基础档不依赖 RT；SW/HW trace 都是按设备实测准入的 provider | WebGPU 可表达不等于集显有足够吞吐；分别测构建、遍历和更新 |
| VSM 全灯型阴影 | conventional map 为可验证基线；virtual page、ray visibility 按灯型准入 | 单一深度投影无法精确表达任意面积光可见性 |
| 4096 灯斜率 ≤25% | 同时约束时间、每像素有效 overlap、噪声和误差，不承诺全场景固定斜率 | 固定样本可限制 shading 成本，但分布构建、动态更新及画质仍随负载变化 |
| 降级时能量绝不增加 | 资源上限单调；物理目标不变；比较多 seed 的均值偏差与时域误差 | 随机估计的单帧亮度不可能普遍逐像素单调；关阴影反而可能增亮 |
| Delta 灯不进 MIS | 区分离散质量、面积密度和立体角密度；仅在共同测度下组合 | 不以一条 blanket rule 代替 delta 分布的正确处理 |
| 面积 × 辐亮度 = 通量 | 按方向积分与面积积分定义功率；photometric/radiometric 分开 | 余弦项、立体角、单/双面和光谱假设不可省略 |
| 同 seed 跨平台逐位一致 | 同配置可复现；跨设备默认数值/统计容差 | seed 不能消除浮点、指令和执行排序差异 |
| 表只增不删、永久墓碑 | stable identity + bounded retirement + 安全 slot 复用 | 大世界长期增删不能无限涨内存 |
| 静态灯运行时≈0 | bake/cache 命中可降低更新成本；保留查找、存储和 streaming 账单 | 不把预计算成本移出计量后称为零成本 |
| 固定 32 人周完成 | 按 P0–P8 退出门估算，完成首切片后再给工期区间 | 缺目标平台、图像基线与实测成本时不提供确定交付承诺 |
| 旧栈保留多个 release | 离线迁移、单向临时 adapter、明确删除门；无长期双 API | 用户允许破坏性更新，优先唯一 owner 和维护成本 |

### 0.4 目标分层不等于缩减最终范围

P0–P6 是发布基线，P7 是顶级实时能力准入，P8 是架构清理。阶段化只改变实施顺序，不将 many-light、面积光、世界 GI、反射、虚拟阴影或工具体验从最终方案删除。透明、毛发、水与体积必须在合同中有独立 consumer 扩展点和明确能力声明，不能默认套用 opaque 假设。

## 1. 产品目标与非目标

### 1.1 首个可发布照明基线

同一份 canonical scene 在运行时、编辑器、离屏验证中拥有相同光照语义，首发覆盖：

- Directional、Point、Spot 的直接照明；Rect、Disk、Sphere、Capsule/Line 以 capability/provider 矩阵逐步开放。
- Directional 与局部光源的动态阴影；先确保基础 shadow provider 的正确性、稳定性和可诊断性，再增加虚拟页、RT 等高端实现。
- Sky/Environment 的 scene-linear miss radiance 和环境照明；环境不允许以未说明的常量黑色兜底。
- SSR/屏幕空间 GI 与 world/probe/environment 覆盖组合；每条路径对屏幕外、遮挡、历史失效与材质不支持给出明确退化。
- scene-linear HDR 合成贯通 exposure、display transform、present 和 EXR/capture；GPU buffer 写入不算画面完成。
- 可选择低端兼容、主流实时、高端质量、reference/capture profile，且每档暴露实际启用的 provider 和资源成本。

### 1.2 不作为首发承诺

- Nanite 等价虚拟几何、任意材质 RT、全透明/毛发/水/体积的统一高质量 GI。
- 任意硬件、任意场景下固定帧时间或“4096 灯恒定成本”。
- 无偏 ReSTIR、跨平台 bitwise 一致、全场景实时 path tracing。
- 仅靠 screen-space 技术实现屏幕外完整 GI/反射。
- 同时维护新旧两套 API、registry、material light owner 或 frame graph。

## 2. 产品参考与应借鉴的原则

本节列出官方设计参考入口，不代表复制内部实现或宣称能力等价；“Prism 的约束”是本方案的设计决策，不是产品现状。整理日期为 2026-10-20；本轮未取得可留档的在线核验结果，也未进行产品实机测试，实施前须重新核对并冻结所用资料版本。

| 参考 | 借鉴原则 | Prism 的约束 |
| --- | --- | --- |
| Unreal Lumen [R1] | Screen trace 先提供细节，再由更可靠的 world representation 补全；GI 和反射共享场景表示但可独立配置 | screen/world 是 provider 链，不将屏幕空间误差隐藏成“GI 已完成”；共享查询不意味着共享 history 或 estimator |
| Unreal Virtual Shadow Maps [R2] | 大范围、高分辨率阴影需要按需页、缓存、失效与可视化 | 虚拟页是 ShadowProvider 的一种实现；必须有 page identity、epoch、resident/miss 和池耗尽行为 |
| Unreal MegaLights [R3] | 通过重要性采样和重建，将高重叠局部灯的 shading/visibility 工作限制在样本预算内 | 固定样本不等于固定画质；记录重要光覆盖率、重建模糊、拖影和分布维护成本 |
| Unity Adaptive Probe Volumes [R4] | 按场景需求自适应布置低频辐射样本，并重视 bake、streaming 与调试 | ProbeVolume 只做低频 radiance provider；必须可诊断 leak、stale、scenario 和 residency，不代替动态 direct/shadow |
| NVIDIA ReSTIR / RTXDI [R5] | reservoir、proposal、temporal/spatial reuse 可缓解 many-light 采样成本；宿主仍负责场景、材质、光线和 GPU 资源 | ReSTIR 是可选 recipe/provider；必须明确测度、PDF、偏差、历史身份和可复现 seed，不是 Light API 或 GPU Scene |

参考核验清单包括：Lumen 的 screen/world tracing 边界；Virtual Shadow Maps 的页缓存与失效；MegaLights 的采样预算及复杂度增大时的质量权衡；Unity APV 的布点、采样及 bake/streaming/scenario 工作流；RTXDI 的宿主集成责任；glTF punctual 单位；WGSL 布局约束。不能以这些参考入口推定产品的全部功能、当前支持平台或性能。Unity 参考入口固定为 Unity 6.0 / URP；Epic 的版本可变入口不作为特定版本能力清单，也不称为最新。GitHub `main` 与可变文档不是冻结的实现依赖，实施各 provider 前须固定版本/commit，复核限制及许可证，并保存引用快照。

- [R1 — Epic：Lumen Technical Details](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine)：screen traces 与后续 world tracing 的互补及限制。
- [R2 — Epic：Virtual Shadow Maps](https://dev.epicgames.com/documentation/en-us/unreal-engine/virtual-shadow-maps-in-unreal-engine)：页缓存、失效和性能诊断。
- [R3 — Epic：MegaLights](https://dev.epicgames.com/documentation/en-us/unreal-engine/megalights-in-unreal-engine)：固定样本直接光与复杂度增加时的质量权衡。
- [R4 — Unity：Adaptive Probe Volumes（Unity 6.0 / URP）](https://docs.unity3d.com/6000.0/Documentation/Manual/urp/probevolumes.html)：自适应 probe、bake、流送及 scenario 的参考入口；具体支持按管线和版本核对。
- [R5 — NVIDIA：RTXDI Integration](https://github.com/NVIDIA-RTX/RTXDI/blob/main/Doc/Integration.md)：采样/重采样库与宿主材质、场景、光线和资源接口的边界。
- [R6 — Khronos：KHR_lights_punctual](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md)：方向光 lux、点/聚光 candela 等导入语义。
- [R7 — W3C：WGSL Memory Layout](https://www.w3.org/TR/WGSL/#memory-layout)：host-shareable 布局、alignment、size 与数组 stride。

参考带来的具体取舍：不照搬 Lumen 的内部场景表示；不将虚拟阴影页设为首个正确性闭环的前置；不将固定样本等同于无限灯数下固定画质；不将 baked probe scenarios 当作任意动态 GI；不将 RTXDI 当作完整渲染器。各自的收益和限制必须在 Prism 的目标内容/设备上重新验证。

只参考公开行为、论文和合法可复用接口。引入第三方实现前单独检查许可证、依赖及 notices；不得将商业引擎受限源码移入 Prism。

## 3. 模块边界与唯一数据流

### 3.1 六个 canonical domain

```text
LightScene        analytic / extended direct lights
EmitterScene      emissive geometry and sampling distributions
EnvironmentScene  sky / atmosphere / environment map / miss radiance
GeometryScene     instance / mesh / visibility / acceleration representation
MaterialScene     material IR / texture / BSDF / emission authority
ViewScene         camera / output / quality / history / capture policy
```

每个 domain 独立拥有数据、revision、delta、序列化与错误；共同携带 `SceneId`、stable handle、generation、device generation、capability、budget 和 explain context。

### 3.2 单向变更传播

```text
Command / Import / Runtime Mutation
  → validation + unit normalization
  → canonical mutation + journal entry
  → domain revision + compact SceneDelta
  → affected GPU ranges / cells / histories
  → transactional GPU reconcile
  → immutable per-view FrameLightingPlan
  → graph execution + ExecutionReceipt
  → HDR resolve + output receipt
```

Delta 至少包含 domain、handle/generation、field epoch、revision、影响范围、历史失效原因、上传依赖和 replay key。删除用 tombstone/retirement，不得依赖 slot 数组重建来隐式清除。

### 3.3 必须禁止的双 owner

- app 与 scene 各自接受作者写入并自行维护 canonical lights；
- opaque PBR/material pass 与 lighting composite 同时写同一像素的最终 direct lighting；
- GI、reflection、shadow 各自构建互不关联的几何/材质真值副本；
- provider 私自创建全局纹理、分配无预算缓存、提交 command buffer 或吞掉 graph failure；
- 输出层二次 gamma、重复曝光，或以 display-referred buffer 作为 HDR 中间值。

实现审查必须明确 opaque shading 的唯一写入 owner。其它模块通过明确的 `LightingContribution` 或 graph resource dependency 接入。

### 3.4 目标模块与依赖方向

以下是责任边界，不要求为了命名立即创建同名 crate：

| 层 | 唯一职责 | 不得承担 |
| --- | --- | --- |
| lighting contracts / schema | 单位、ID、snapshot/delta、signal、plan、错误与 ABI schema | GPU device、资源分配、平台 feature 探测 |
| canonical store / authoring adapter | 校验、作者数据、journal、资产引用和序列化 | shader、最终预算和 pass 提交 |
| GPU scene / visibility / material | stable tables、可见表面、材质求值和共享几何表示 | 私有第二灯表或第二材质真值 |
| planner / budget controller | 每视图 provider 选择、资源准入、退化与 explain | 编码时临时改变策略 |
| direct / shadow / GI / reflection providers | 经批准 plan 的工作生成与信号输出 | 自建世界、独立曝光和私自 submit |
| temporal / composition / output | 信号重建、唯一 HDR 合成、显示及 capture | 重新选择光照算法或重复积分 |
| app composition / diagnostics | 装配、调度、receipt、debug、证据采集 | 让底层依赖 editor 或 app |

依赖方向为 `contracts ← scene/query primitives ← providers ← composition`；planner 通过 manifest/contract 发现 provider，不反向依赖具体 GPU 实现。Provider 的 GPU 编码器可有后端实现，测试不应为引入 CPU oracle 而依赖窗口或编辑器。

## 4. 作者 API 与数据合同

### 4.1 作者表达意图，planner 选择实现

```rust
let key = world.lighting().add(
    Light::spot()
        .intensity(Candela::new(1_500.0))
        .inner_angle(Degrees::new(18.0))
        .outer_angle(Degrees::new(25.0))
        .profile(PhotometricProfile::ies(profile))
        .shadow(ShadowRequest::Auto)
        .contributes(Contribution::DIRECT | Contribution::SPECULAR)
        .mobility(Mobility::Dynamic),
)?;
```

API 规则：

- `Candela`、`Lumens`、`Lux`、`Nits`、`Radiance`、`EV100` 使用不同类型/方法；禁止一个裸 `f32` 在上下文中隐式变单位。
- transform、颜色空间、色温、IES/cookie、source extent、影响范围、linking、贡献域和 shadow intent 可独立编辑。
- 输入拒绝 NaN、Inf、负通量、退化 transform、非法 cone、过期 asset handle；编辑器 clamp 必须给出原值与修正值。
- `Auto` 只请求由 planner 选 provider；resolve 后必须显示实际 provider、降级原因和成本。
- mobility 表示内容更新意图，不直接绑定某种阴影算法或缓存永久有效。
- 结构化 `LightingError` 必须可序列化并提供稳定 code、field path、subject identity、修复建议。

### 4.2 灯型准入顺序

首发 mandatory：Directional、Point、Spot、Environment。后续按垂直切片准入 Rect、Disk、Sphere、Capsule/Line，再开放 emissive mesh/many-light。任何灯型的“支持”都指明 direct、shadow、GI/emitter、profile、材质和平台的支持矩阵；不得用 enum 存在或 CPU oracle 通过作为产品支持证据。

### 4.3 单位与能量预算

物理单位转换在 canonical boundary 完成；shader 接收已定义的 scene-linear/radiometric payload。每个 contribution 标记 direct、diffuse indirect、specular indirect、volume 等域和 energy provenance。Environment、lightmap、probe、emissive sampling 与实时灯不可无意重复注能。

Photometric → RGB/radiometric 的转换必须记录工作色域、参考白和采用的光谱/效率近似；不能声称仅从 lux/candela 无损恢复光谱功率。EV100 是曝光控制量，不是灯能量单位；nits 是亮度，不是所有 pass 的统一输出类型。

导入器使用独立版本化 mapping：glTF punctual 依 [R6] 保留原始单位；USD/其它 DCC 则读取其强度归一、面积和曝光语义，不能统一写成“所有面光都是 nits”。IES/cookie 是否重归一总通量必须可配置且写入资产 metadata。

### 4.4 采样与贡献的数学合同

每种 sampler 声明 `sample/evaluate/pdf` 的共同域、测度、单/双面、归一和退化情况。基础关系为：

```text
有限面积光：Φ = ∫_A ∫_Ω+ L_e(x, ω) |n·ω| dω dA
均匀单面 Lambert emitter：Φ = π A L_e （radiometric，L_e 为常量）
面积到立体角密度：p_ω = p_A · r² / |n_light·(-ω)|
多分布混合：p_mix = Σ α_i p_i，Σ α_i = 1，且各 p_i 使用共同测度
```

Delta direction/position 用离散 tag 和相应概率质量表达；不拿一个有限 `p_ω` 冒充 Dirac density。MIS 权重只比较可共同表达的分布；不可采样的 delta 路径按所用 estimator 的明确规则处理。

`LightingContribution` 必须标记输出是 irradiance、incident radiance 还是已乘 BSDF 的 outgoing radiance。只有最后一种可以直接进入对应表面颜色合成；probe 的 irradiance 不能再当 radiance 积一次。近似 LTC、采样面积光和 emissive triangle 必须共享源尺寸/方向/单位语义，并登记各自误差边界。

### 4.5 正交策略与非物理艺术控制

Mobility、shadow request、linking、direct/indirect/specular participation、体积贡献和可见性互相独立。Static/Stationary 不是绕过 dirty tracking 的授权；运行时修改不符合 bake provenance 时拒绝、失效重算或显式降级。

艺术性 indirect boost、specular scale、非物理衰减等作为独立 override：默认关闭，标记 `NonPhysical`，保留到 capture/AOV，不能通过修改基础能量数据污染物理 reference。Light linking 的 bitset/集合由项目配置，不将固定业务通道写死进基础合同。

### 4.6 灯型与环境的目标支持矩阵

下表是分阶段设计，不是当前实现列表。`P2/P3` 等标记对应 §12 的验收阶段；只有该灯型在特定 profile/backend 的所有必要门通过，才能显示为“支持”。“有光”与“有正确阴影”分开登记。

| 作者对象 | 主要输入与约束 | Direct 路径 | 可见性/阴影合同 | GI/环境职责 |
| --- | --- | --- | --- | --- |
| Directional | lux 或显式 radiometric irradiance；方向必须有效 | P2：delta-direction 求值 | P3：稳定级联/clipmap；P7：virtual page/ray 可选 | 通过场景表面反射进入 indirect；天空不是隐式附加项 |
| Point | candela；或按完整球面角分布归一的 lumen | P2：punctual，半径与衰减明确 | P3：cube/等价全向 map；P7：ray 可选 | 不用调大 source radius 冒充真正球面发射器 |
| Spot | candela；或按实际 cone/profile 积分归一的 lumen | P2：punctual × 已定义的角分布 | P3：透视 map；IES/cookie 的投影和归一各有语义 | 不能用硬锥立体角代替平滑内外锥的积分 |
| Rect / Disk | 面积、朝向、单/双面；nits/radiance 或归一后的 lumen | P4：LTC 近似或面积采样，分别记录误差 | 单 map 为显式近似；面积 visibility 采样单独准入 | 与 emitter distribution 共享源 identity，不重复贡献 |
| Sphere | 正半径、辐亮度/总通量、发射侧定义 | P4：可见球面/立体角采样或声明过的近似 | 对有限源域求 visibility；不能直接宣称 point shadow 等价 | 近场、源内点和半径趋零行为分别定义 |
| Capsule / Line | 长度、半径、轴向和功率分布；区分有限面积 capsule 与理想 line | P4：专用 sampler 或带偏差声明的近似 | 不因缺页投影而宣称无成本软影；按 provider 声明 | 退化为球/点必须显式转换或拒绝，不能偷偷改单位 |
| Mesh emission | MaterialScene 的真实 emission、三角面积、UV、纹理和变形 revision | P4：emitter sampling；是否进入实时 direct 可独立配置 | 共享 geometry/material visibility，支持范围显式 | 可见自发光与对外照明分离；禁用后者不得隐藏前者 |
| Environment / Sky | scene-linear map/程序天空、旋转、强度和 importance distribution | P2：明确环境 diffuse/specular 基线；后续可采样 | 可见性由声明过的 occlusion/query provider 提供 | 独立 EnvironmentScene；区分背景可见、照明和 trace miss |

附加能力采用独立字段矩阵：IES、cookie、barn doors、色温、非均匀 transform、双面、light linking、Static bake、体积贡献。基础灯型准入不能自动点亮所有附加能力。运行时返回 resolved capability；导入不支持的属性时保留源 metadata，并选择明确拒绝或带报告的有损转换。

有限影响范围是预算近似，不等于物理光传播在该距离终止。若使用平滑 cutoff，必须进入 CPU/GPU oracle、重要性估计与 capture metadata；不能在 shader 隐式加窗、在离线 reference 却使用无限逆平方，然后把差异当作采样噪声。

## 5. GPU Scene、revision 与生命周期

### 5.1 Stable identity

GPU handle 使用 `{slot, generation}`；逻辑资产 identity 与 GPU slot 分离。所有缓存键至少包含 source identity/generation、受影响 revision、provider version、view/history identity、device generation。slot 复用不能复用 generation；generation wrap 有明确防护策略。

### 5.2 增量上传事务

```text
Prepare ranges/resources
  → validate generation + layout hash + device generation
  → encode copy/dispatch
  → submit
  → receive submission proof
  → publish committed revision
  → retire old resources after proof/fence
```

提交失败时 canonical scene 保持有效，GPU committed revision 不前进；下帧可重试或明确退化。禁止“先更新 CPU revision，再假定 GPU 已同步”。recovery 必须从 canonical snapshot/revision 重建，不从失效 GPU cache 推断真值。

`Queued/Submitted/Completed` 分开记录：提交成功仅证明工作已入队，不能据此立刻销毁仍在飞行的资源。发布只读 snapshot 要绑定队列依赖；retirement 必须等待覆盖该资源所有使用者的 completion proof。跨队列不可比较无共同时间线的裸序号。

### 5.3 ABI

Rust schema 是唯一 ABI 源，自动校验 WGSL layout、size/alignment/offset/stride/hash/version。padding 必须初始化；invalid、empty、neutral、miss 用显式 validity/tag 表达，不以全零魔法值承担多重语义。

`repr(C)` 不自动满足所有 WGSL uniform/storage 布局；按 [R7] 生成专用 GPU payload，显式用 `u32` 位域打包小整数并验证 stride。不要沿用原附录“32B 对齐、60B 实占”而不定义实际数组步长的表述。ABI 变更同时更新 shader/cache key、录制数据与 golden，禁止仅改主版本号后跳过布局核对。

## 6. Per-view Planner 与 provider 选择

Planner 输入：scene snapshot/revisions、view、实际 capability graph、quality profile、history validity、residency、latency/VRAM budget、确定性策略。输出不可变 `FrameLightingPlan`，附完整 `PlanDecision`。

```rust
enum PlanDecision<T> {
    Selected(T),
    Degraded { selected: T, from: T, reason: PlanReason },
    Deferred { until: FrameId, reason: PlanReason },
    Rejected { reason: PlanReason },
}
```

provider manifest 至少声明：版本与 owner、输入 revision、支持的光源/材质/几何、能力要求、预算模型、资源上限、输出 signal、fallback 链、已知偏差、history schema、determinism mode、证据门。

provider 切换使用 hysteresis、min-residency 和速率限制。不可因瞬时测量抖动每帧在 SSR/world、exact/stochastic、map/VSM 间切换。planner 是唯一有权降级的层，execute 不得擅自选第二方案。

### 6.1 可执行性与失败边界

`Defined → Implemented → Validated(profile/backend) → Admitted(view/frame)` 四态不得合并。枚举存在、CPU twin 可跑或 shader 能编译，均不自动获得 GPU production admission。Manifest 必须同时解析到具体执行器、输入/输出 schema 和证据版本；缺任一项返回 `UnavailableImplementation`，不能只把 recipe 加白名单。

Direct 与 GI 各自持有明确的 work contract，不能把接收 direct light samples 的 backend 注册成 GI 以绕过准入。CPU twin 验证算法与语义，不冒充生产执行后端。

执行时遇到 OOM、设备丢失或过期资源，返回结构化失败并使受影响输出无效；只能使用 plan 中预先批准、已预算且仍有效的替代分支。否则由宿主执行预定的丢帧/保留最后有效帧策略，下帧重新规划，不能读未初始化输出。

### 6.2 各档位目标 provider 组合

| 能力/质量 | Direct | Shadow | GI | Reflection |
| --- | --- | --- | --- | --- |
| 低能力 | exact cluster + environment | bounded conventional map/明确无影 | probe + environment | probe/environment |
| 主流 | clustered，overflow 时分批或 stochastic | conventional + 局部 contact（经验证后） | screen + probe/world fallback | SSR + environment/world fallback |
| 高端 | stochastic many-light/ReSTIR（单独准入） | virtual page 和/或 ray provider（单独准入） | screen + world trace + adaptive cache | SSR + world trace + probe fallback |
| reference | reference integrator | reference visibility | reference integrator | reference integrator |

该表是规划目标，不表示各 provider 当前已实现。CapabilityGraph 必须来自运行时设备探测与 validated limits，不可只依据 API/adapter 名称推断硬件能力。

## 7. Direct、Shadow、GI、Reflection 语义

### 7.1 Direct / many-light

Exact clustered 用于低中 overlap、可控成本和确定性基线。cluster overflow 必须可观测并走分批、列表扩容、stochastic 或有优先级的显式裁剪。Many-light 使用 source distribution → candidate proposal/PDF → target → visibility → estimate；reservoir 记录 measure、proposal PDF、source generation/revision、surface/view identity、visibility revision、age、confidence 和偏差声明。

灯数、有效 overlap、发光三角数和样本预算分别计量。固定样本只界定采样/求值工作量，不能抹掉 light tree/distribution 更新与 shadow/AS 成本。按材质/光型执行族分桶和 SoA 访问优化须实测，不承诺“每 tile 只 switch 一次”或所有新灯型零分支。

Reservoir 的 target、累计权重、候选数及归一因子由 estimator schema 定义；source PDF 大于零只是必要条件。Temporal/spatial reuse 要处理源与受体位置变化、必要的 Jacobian、visibility reuse 与截断策略；biased/unbiased 模式分别验收，不宣传通用无偏。

### 7.2 Shadow

Shadow 请求与 shadow provider 分离。provider 组合可包括 conventional map、clipmap、virtual pages、ray visibility、contact detail；实际组合由 profile 和 capability 决定。page key 包含 light/view/caster revision；缓存必须能回答“为何命中、为何失效、为何 miss”。pool full 不准无界分配或静默全黑。

区分 Virtual Shadow Map 与 Variance Shadow Map：本方案称前者为 `VirtualPageShadow`，moment/variance filtering 是另一独立算法，不能因都缩写 VSM 而混用。深度 PCF/PCSS 与 moment filtering 的格式、guard band、mip 和跨页读取各有 contract。

Conventional 基线为方向光稳定级联/clipmap、Spot 透视和 Point cube/等价全向投影；实现可选但图像门固定。Rect/Disk 单深度图只能提供声明过的面积阴影近似，真实有限面积可见性须对光源域积分/采样。Capsule 不可因“无阴影页”就宣称支持软阴影。

VirtualPageShadow 页状态为 `Absent → Requested → Allocated → Rendered → Resident → Dirty/Evicting`；receiver feedback 驱动需求，light-local/cell-local caster epoch 驱动失效。颜色/强度变化通常不使几何深度缓存失效；形状、投影、caster deformation/opacity/WPO 则按局部影响范围失效。全局 revision 不直接进入每页失效比较，避免一盏灯修改清空所有页。

预算同时限制驻留页、每帧新绘制页、dirty caster 工作量和 filter taps；重要性由屏幕贡献、对比度、运动和作者优先级合成，不按固定“先关所有点光”决定。缓存 miss 的保守/近似值由 profile 声明；contact shadow 不能修复屏外缺失遮挡。

### 7.3 GI

GI 输出 diffuse indirect radiance，不是环境颜色/遮蔽的混称。分层 coverage 顺序：screen detail → world representation/trace → adaptive probe/cache → explicit environment miss。每次 coverage handoff 说明 confidence、漏光/遮挡偏差与失效条件；不能重复累加同一能量路径。Probe/cache 是低频 fallback 与远场支持，不冒充高频动态 indirect。

Coverage 选择与 MIS 是两个层次：coverage/confidence blend 是有偏近似融合，只有拥有可比较 PDF 与共同积分域的 estimators 才称 MIS。Screen trace 命中当前 scene color 不能未经路径分类直接当二次反弹 radiance，避免读取本帧自身结果形成递归、重复 direct 或曝光污染。

ProbeField 支持稀疏多级 brick、世界分区 residency、validity、几何感知 leak 权重、更新 age、scenario provenance。Baked APV 风格数据与动态 ray-updated probe 是不同 provider，不能把可切换 bake scenario 写成任意动态场景 GI。Probe spacing/SH 阶数按误差及预算选，禁止固定 1m 或将 32³ 整体当最小流送 brick。

SW trace 的 BVH build/refit/compact、TLAS 实例、三角/材质 payload 和 traversal 全部计费；动态拓扑与变形分别处理。长射线、薄墙、alpha-tested foliage、高 emissive contrast、快速开门和昼夜切换必须进入高端 GI 验收。

### 7.4 Reflection

SSR 处理当前屏幕内高频细节，world/probe/environment 补屏外覆盖；roughness、法线变化、反射距离、history validity 进入 plan。Reflection history 与 GI/shadow history 独立，roughness 分布和薄几何必须纳入 golden scenes。

SSR 输入使用有定义的 scene-linear radiance 阶段，不读取已 tone-map 的 present texture；排除自反馈并定义反射递归截断。世界反射的材质求值、alpha/transmission 支持和 trace representation 质量独立准入。Planar reflection 是可选通用平面 consumer，不在基础层写死为水面专用；每个额外 view 都消耗独立预算。

### 7.5 Emitter 与 RadianceQuery

trace 命中只提供 surface identity/attributes，不等于已获得正确辐射。`RadianceQuery` 必须通过命中 instance、primitive、barycentric/UV、材质 generation 和纹理 revision 解析真实 material emission/BSDF。unsupported material、无 UV、stale material、alpha/transmission 的行为必须显式，不允许常量 triangle radiance 冒充生产路径。

### 7.6 非 opaque consumer

透明/薄透射、毛发 BSDF、水面和参与介质通过材质/介质 capability 与各自 signal 输出接入共享 LightScene、EmitterScene、query 和预算。它们分别声明 sorting/多层深度、transmission visibility、各向异性与 volume integration；不共享 opaque 的单深度历史假设。不支持时使用明确的 preview fallback 或拒绝，不能静默改成 Lambert opaque。

## 8. Temporal reconstruction 与 HDR 输出

每种 signal（shadow、diffuse GI、specular reflection、volume、transparency）拥有独立历史键、motion/reprojection 规则、variance/confidence、clamp、accept/reject、reset reason 和工作预算。禁止一个万能 history/blur。

固定 seed 模式仍可使用确定排序与重建，不能为追求可复现而自动关闭所有 denoise，导致测试不再覆盖生产路径。Deterministic replay 锁定 provider、sample sequence、DRS 和自动质量；跨设备容差与同设备 bitwise 测试分别报告。DRS、camera cut、曝光尺度变化及 jitter 在 history contract 中分别定义 resample、rescale 或 reset。

所有 lighting contribution 在 scene-linear HDR 工作空间内组合。固定顺序由输出契约定义：

```text
opaque surface resolve
 → direct + shadow visibility
 → diffuse/specular indirect contributions
 → signal-specific denoise/reconstruction
 → scene-linear HDR composition
 → exposure
 → display transform (SDR/HDR output-specific) → present / display-referred capture
```

每个目标具有显式格式、色域、alpha、exposure owner 与 lifetime。测试必须从最终输出或可追溯的 HDR target readback 验证像素；storage buffer parity 不能代替像素路径。

Scene-linear EXR/AOV 从曝光/显示变换前独立分支导出，附工作色域及 exposure metadata；display-referred 截图从输出变换后导出，二者不可混称。默认 scene color 目标要求 `Rgba16Float` 或经论证等价格式，不能先夹到 `Rgba8Unorm` 再声称恢复 HDR。

若采用 pre-exposure，所有受影响 signal 与 history 记录同一缩放约定，最终只还原/应用一次。SDR 与 HDR10/scRGB 等输出分别检查 device/surface 能力、transfer、色域和 metadata；`Rgba16Float` 中间目标本身不证明显示器 HDR 输出完成。未支持的 HDR output 返回明确错误，可经用户 policy 回落 SDR。

Opaque closure resolve 提供真实 per-pixel surface ID、位置/深度、normal、motion、material/closure 和 coverage；lighting 只消费这些可见表面。Synthetic surface batch 是测试 fixture，不可把最多若干 sample 的 storage buffer 铺满屏幕充当场景集成。

## 9. 性能与内存：预算先于算法

### 9.1 三本账

每 view、每 pass 记录 CPU extract/build/plan/encode/submit，GPU direct/shadow/GI/reflection/reconstruct/present，VRAM persistent/transient/upload/residency/reserve。预算 admission 在 graph execute 前完成。

Pass manifest 申报 worst-case 与预计成本、transient/persistent/upload bytes、灯/样本/ray/page/brick 数、同步依赖、质量收益、偏差、降级目标。实测偏离预算时更新估计模型，但不能篡改当前帧 plan。

### 9.2 固定降级顺序

1. 剔除无屏幕影响工作和不可见资源；
2. 合并/批处理工作、复用仍有效缓存；
3. 降低远处或低重要度更新频率；
4. 降低内部比例、样本/ray/page 数并保持关键近景下限；
5. 选择已批准的更低成本 provider；
6. 对局部贡献做带 reason 的降级或拒绝；
7. 只有项目 policy 明确要求时才整帧失败。

不能通过默认关闭灯、阴影、GI 或关键材质贡献来伪造性能通过。

### 9.3 控制变量和目标承诺

每个公开性能数字必须绑定 GPU/driver/API、CPU、OS、场景 commit/hash、相机路径、光源数量/overlap/shadow ratio、几何/材质规模、输出与内部分辨率、profile、seed、热稳态、采样区间和采集工具版本。

以每个目标平台的刷新预算为总预算，提前划分照明 GPU 子预算和 VRAM ceiling；子预算初期只作为工程上限，必须以真实 GPU 数据校准。报 P50/P95/P99/max、CPU/GPU 分项、VRAM peak/resident、upload、overflow、miss、cache hit、queue wait、PSO miss、hitch attribution。只给平均帧时间不通过。

### 9.4 自动质量控制

QualityController 读取有置信度的 GPU timestamp/CPU pacing/VRAM pressure，以滞回控制器调低优先级工作，按 §9.2 决策顺序执行；DRS 与低重要度更新频率是候选旋钮，不固定为每种场景的第一个动作。恢复质量速度低于降质速度并设置最小驻留窗口，避免振荡。控制器有 deterministic/offline 固定模式；自动调节结果完整写入 telemetry/replay。

### 9.5 1440p / 60 Hz 初始工程预算示例

下表是待校准的设计分配，不是现有测量、硬件承诺或发布指标。目标例为 2560×1440 输出、60 Hz（整帧约 16.67 ms）；内部比例、样本数和 provider 必须随 benchmark 记录。只有选定具体 GPU/功耗档后才可转为平台准入门。

| 照明工作项 | GPU 预算目标（ms） | 计费边界 |
| --- | ---: | --- |
| 场景增量与光源 distribution | 0.25 | GPU table 更新、distribution 更新；CPU 时间另记 |
| Shadow | 0.70 | 阴影相关剔除、绘制/trace、filter 和页管理 |
| Cluster / light lists | 0.15 | 构建、overflow 检测与已批准分批 |
| Direct resolve | 0.80 | 候选/BSDF/visibility 消费、direct 输出 |
| GI sampling / tracing | 0.65 | screen/world 的采样与材质查询 |
| GI reconstruction | 0.40 | temporal/spatial、variance、history |
| Reflection | 0.40 | 独立 trace、重建和 coverage handoff |
| HDR composition / output | 0.25 | 合成、曝光、显示变换；capture 额外记账 |
| Probe / cache maintenance | 0.35 | 更新、流送整理与有效性维护 |
| 调度与突发余量 | 0.35 | 不预先分给常态工作 |
| 合计 | 4.30 | 不含基础可见性、主几何、非照明后处理等 |

这是一组串行等效工作预算；有异步重叠时同时报告各项 GPU elapsed、总 GPU critical path、queue wait 和 CPU frame pacing，不将重叠 pass 时间相加冒充整帧耗时。共享 AS 构建/更新按统一 renderer 账本登记一次，照明报告占用及摊销；不得因“其它模块构建”而漏记总成本。

没有可用 timestamp 时标记 GPU 分项未测，不用 CPU encode 时间代替。异步 compute 是可选优化；单队列串行是有效实现，不能把 API 名称当成多队列或必然提速的证据。大批 topology 更新、灯分布重建和 streaming burst 要单独记录 P99/max 与限额执行行为。

### 9.6 显存容量推导与有界池

统一使用 MiB = 2²⁰ bytes。一个可讨论的主流 profile 初始照明相关资源 ceiling 为 512 MiB；它是预算示例，不代表任意世界规模均能驻留。共享主 G-buffer、几何/纹理和 AS 另外记入 renderer 总账并在照明 Explain 中显示引用，不得把照明 512 MiB 宣传成整引擎显存。

| 照明池/资源 | 初始分配（MiB） | 上限包括 |
| --- | ---: | --- |
| HDR color / resolve | 64 | 目标和必要 ping-pong |
| Reservoir / signal histories | 112 | 实际 ABI、缓冲份数、分辨率及 frame overlap |
| Shadow pages / atlas | 96 | physical pages、border、metadata、反馈 |
| Probe / radiance cache | 64 | resident bricks、validity、更新 scratch |
| Lights / distributions / clusters | 32 | stable tables、tree/list、overflow scratch |
| 其它照明 transient / reconstruction | 64 | alias 后峰值，不是所有逻辑纹理之和 |
| Upload / readback | 16 | 有界 staging ring；capture 超额单独申请 |
| 预留 | 64 | alignment、backend 开销和恢复峰值 |
| 合计 | 512 | 任一池溢出都必须重新准入或结构化拒绝 |

必须从尺寸算出容量，而不是反过来给算法贴一个看似很低的 MB 数：

- 2560×1440 `RGBA16F`：`2560 × 1440 × 8 / 2²⁰ = 28.125 MiB`；两张为 56.25 MiB，未含 mip、额外 frame in flight 和分配粒度。
- 1280×720（两个方向各半，不是半像素数）、32 bytes/entry 的 reservoir 双缓冲：`1280 × 720 × 32 × 2 / 2²⁰ = 56.25 MiB`。32 bytes 是算例，不是 §7.1 所有 provenance 都能直接内联的 ABI 承诺；实际 schema 决定 stride 和 side tables。
- 128×128、4 bytes/texel 的裸深度页为 64 KiB；64 MiB 仅容纳 1024 个裸页，加入 border、page tables、feedback 和多版本后有效页数更少。
- BVH/AS 按 node stride、leaf/triangle payload、instances、scratch、refit/compact overlap 与 resident cells 推导；不继承未经当前 ABI 与内容验证的“200 万三角固定占 130 MB”假设。

Graph aliasing 只在 lifetime 与 completion 证明无冲突时生效。Recovery、resize、profile 切换中旧/新资源重叠也进入峰值预算；不足时 drain/分阶段重建，不能先超额分配再补 Explain。

### 9.7 多视图、公平性与 streaming

为主相机、编辑器视口、反射 view、缩略图、capture 配置共享设备总预算与各 view 配额。共享 scene/distribution/AS 只存一份；view-dependent lists/history 分开核算。低优先级 view 可降低更新率或暂停，必须显示状态；不得因打开第二视口无声挤爆主视图。

Streaming 基于 camera velocity、cells、shadow receiver 和 trace coverage 预取，严格限制每帧上传、AS build 和 page/brick 初始化工作。缺页时保留有 provenance 的低频/低分辨率替代，不将陈旧数据永久伪装为命中。编辑器启动和 PSO 首次使用记录 cold/warm 两套耗时，异步预编译与持久缓存有版本键和取消点。

### 9.8 性能模型与交叉点实验

以 `N` 表示驻留灯数、`K` 表示可见表面的有效 overlap、`U` 表示本帧变更灯数、`E` 表示发光 primitive 数、`P` 表示着色像素数、`S` 表示每表面样本数。Direct 成本至少拆成：

```text
T_direct = T_upload(U) + T_distribution(N, U, E)
         + T_lists(N, K, view)
         + T_estimate(P, K or S, material, visibility)
         + T_reconstruct(P, motion, history)
```

Exact 与 stochastic 的切换阈值来自相同内容/设备上的交叉点实验，而不是固定为“64 灯”。每个 provider 的成本拟合只在已测范围内有效，极端 overlap、全灯运动和场景首次载入走单独 burst 上界。未测输入返回保守估计或受限 probe run，不能当作零成本。

最小实验集分别控制：灯数 `8/64/512/4096`；低/中/高 overlap；静止与大量灯同时修改；静态与变形遮挡物；低/高 emissive primitive 数；静止与快速相机运动。先做单变量阶梯，再做高风险组合；每组同时记录耗时、噪声、拖影、亮点遗漏、内存和资源更新。

Stochastic 在固定样本下即使耗时稳定，也可能因重要灯发现不足而质量失败；Exact 即使画质正确，也可能因 overlap 超预算而性能失败。准入要求两者同时达标，禁止仅以灯数斜率或平均 FPS 选赢家。BVH/分布增量更新还须与定期重建比较退化程度，设置质量触发的重建预算，避免“每帧便宜但长期遍历越来越慢”。

## 10. 易用性、编辑器和诊断

作者常用流程只需要选择光型、输入正确单位、定位/调形、指定 direct/indirect/specular/shadow 意图、选 profile 并查看解释。系统负责表示选择与预算；系统不能隐藏被拒绝的贡献。

首发 UX 交付：

- 清晰的光源 inspector：物理单位、色温/色域、IES/cookie、影响范围、mobility、贡献域、阴影请求。
- 可组合 preset：Indoor、Outdoor、Stylized、Showcase；preset 显示变更差异，不覆盖资产局部显式设置。
- `Explain(view, pixel, light?)`：回答哪个 provider 生效、为什么降级/未贡献、预算花在哪、历史为何拒绝。
- debug overlays：cluster/overflow、light importance、shadow page/texel density/miss、probe brick/residency/leak risk、GI/reflection coverage/confidence、history reject、HDR/exposure。
- profile 对比与可回滚设置，capture/replay 包含 scene hash、domain revision、provider version、quality、budget、seed、device generation 和输出设置。
- bake/预计算支持增量、取消、重试、进度、输入 hash、输出差异和版本迁移；失败不得毁坏最后一份有效结果。

常见问题必须能被具体定位：光强单位错、范围过小、cluster overflow、缺失材质/UV、shadow page 未驻留、world miss、history stale、预算拒绝、设备不支持、HDR transform 错。

### 10.1 易用性验收任务

验收使用新建场景、默认 profile，不要求作者先理解 reservoir/BVH：添加并调整一盏物理聚光灯；定位一个“有灯但不亮”的像素；理解一次质量降级；切换 SDR/capture 并复现同一曝光；取消并重试一次 bake。记录完成时间、操作数、误操作、错误恢复和用户反馈，在首次外部试用建立可重复基线。

`Explain` 默认显示简短结论，例如“阴影：Conventional；请求 Auto；虚拟页实现尚未准入”，高级展开再显示 source/view ID、revision、预算与 receipt。Debug readback 按需异步执行，不因开启 inspector 造成每帧 GPU 同步。配置按项目 profile → 场景 → view → 显式局部 override 合并，显示来源与最终值；算法细节集中在高级面板。

## 11. 可扩展性、维护性和质量门

### 11.1 新灯型准入 checklist

1. Canonical 数据、单位、序列化、迁移和非法输入；
2. stable identity、revision/delta、ABI payload 和 generation 生命周期；
3. sampler/evaluate/PDF/measure/贡献域与 CPU oracle；
4. direct provider、shadow 矩阵、emitter/GI participation 的明确支持声明；
5. planner capability、budget、Explain、debug view；
6. shader/layout contract、GPU intermediate、HDR golden、failure injection；
7. 目标 profile 的性能斜率、内存和回归基线。

### 11.2 新 provider 准入 checklist

Provider 版本化并登记 owner、能力、输入输出、偏差、资源成本、history schema、fallback、有界性、确定性和证据要求。新增算法不应让每个 pass 新增私有 registry/if-else；依赖层只能朝 contracts → implementation → app composition 单向，不得环依赖。

### 11.3 CI gate

- layering/dependency lint；最终产品 crate 的 `bevy_*` 依赖门；
- ABI/layout/hash golden；canonical round-trip 与 replay schema migration；
- CPU oracle、边界/属性测试、确定性 seed；
- shader compile + render graph structure；
- physical GPU intermediate + final HDR image tests（GPU CI 必须 fail-close，不能把 skip 当 pass）；
- device loss、pool exhaustion、partial submit、stale revision、OOM/fallback 注入；
- golden image 指标 + 结构化差异图；
- 代表场景 benchmark，P50/P95/P99、VRAM、热稳态和斜率门；
- 无效资产/unsupported case 产生稳定错误码且不得静默变黑。

## 12. 破坏性迁移与阶段计划

| 阶段 | 范围 | 验收门 | 不通过时的处理 |
| --- | --- | --- | --- |
| P0 语义收敛 | canonical owner、units、identity、revision、error/replay schema | 两份独立真值归并；序列化、delta、replay 和拒绝原因稳定 | 停止加 provider，先修 owner/契约 |
| P1 GPU transaction | stable tables、dirty ranges、proof、retirement、recovery | partial failure、slot ABA、设备代际和重建测试 | 不进入像素功能叠加 |
| P2 Direct→HDR | Directional/Point/Spot + material + shadowless direct，最终 HDR target | physical GPU final HDR readback 与 CPU oracle/金样符合误差；接到 present/EXR | 保留旧路径仅作迁移 fixture，不宣布照明闭环 |
| P3 Shadow | 一个可发布 shadow provider，caster epoch、filter/bias、池管理 | 遮挡、移动、缺页/池满、历史和 recovery 的 GPU 图像证据 | 该 profile 明确禁用并解释，不伪称支持 |
| P4 Area/Emitter | area lights、material emission、distribution、真实 RadianceQuery | PDF/measure、近场、遮挡、动态材质、high-overlap 图像/性能 | 降级为实验 provider，禁止默认发布 |
| P5 GI/Reflection | screen + world/probe/environment coverage，各自 reconstruction | disocclusion、屏外、镜面 roughness、漏光、能量守恒/重复注能 golden | 不使用“完整动态 GI”宣称 |
| P6 Productization | inspector、Explain、debug、preset、自动质量、capture/replay | 常见故障可解释定位；目标平台负载可复测 | 不开放给非开发用户 |
| P7 High-end | ReSTIR、virtual shadow、HWRT、advanced cache、volume | 每 provider 单独 go/no-go；性能收益、偏差和支持矩阵达标 | 保持可选/关闭，移除默认路径风险 |
| P8 Cleanup | 删除旧 API/registry、Bevy lighting 与 render dependencies、双写 | 依赖树、源码搜索、CI layering 与产品 smoke 全过 | 不保留“默认关闭但可误启”的旧生产实现 |

破坏性升级策略：只在明确版本边界一次性迁移作者 API、资产 schema、GPU ABI 和 replay 格式；提供离线 migration tool、迁移报告与可恢复备份，但不在运行时保留双向兼容层。旧数据无法无损迁移时，工具必须阻断并列出受影响资源。

## 13. 验收场景与发布门

### 13.1 Golden scene 套件

| 场景 | 检查重点 |
| --- | --- |
| 室内点光/聚光 | 单位、衰减、锥角、IES、动态阴影、接触/漏光 |
| 户外方向光/天空 | 大范围阴影、环境光、曝光、双重注能 |
| 灯数阶梯 8→4096 | overlap、overflow、exact/stochastic 交叉点、GPU 时间斜率、内存 |
| area shape 邻近表面 | PDF/measure、近场、遮挡、软影稳定性 |
| emissive-heavy | distribution update、材质纹理、reservoir identity、动态 emission |
| 动态几何/材质 | generation、BVH/AS reorder、history reject、非黑 miss |
| roughness sweep | SSR/world/probe handoff、接缝、时域噪声与拖影 |
| probe/cached world | brick streaming、leak、stale read、scenario 切换 |
| 大世界流送 | cell load/unload、shadow page、AS/probe residency 和 hitch |
| failure matrix | OOM、池满、unsupported、device lost、submit partial、stale proof |
| transparency/thin geometry | 逐项声明支持范围、误差和 fallback |
| determinism/replay | 固定 seed、排序、CPU/GPU tolerance、跨设备容差 |

### 13.2 通过标准

每个场景在声明的平台/profile 下提供源代码 commit、内容 hash、设备/驱动、分辨率、参数、warm-up、测量时长和原始结果。图像指标按场景选择：绝对/相对 HDR radiance error、边缘/阴影差异、时间稳定性、SSIM/感知指标；所有阈值在基线建立前固定，不能因失败事后放宽。

证据从低到高：数学/contract → CPU oracle → shader/graph → physical GPU intermediate → 最终 HDR 像素 → failure/recovery → 性能 P50/P95/P99 → 编辑器可用性。上层缺失只能是 partial/unverified。

状态枚举：`PASS`、`FAIL`、`SKIPPED`、`SKIP_UNVERIFIED`、`BLOCKED`。CI 的 required GPU job 中任何 skip 都使门禁失败。

### 13.3 可直接转测试的首批断言

下列是验收方法及初始阈值建议，不是当前测试结果。P0 固定 fixture、阈值、采样停止条件和允许偏差；之后按版本变更，失败时不能临时改阈值。涉及源形状或 cutoff 的测试必须固定其适用假设。

| 断言 | 测量方法 | 初始通过条件 |
| --- | --- | --- |
| 单位与积分 | 无 profile 的各向同性 point；均匀单面 Lambert 面光；平滑 spot 单独积分 | CPU 双精度 oracle：`Φ=4πI`、`Φ=πAL`；数值积分相对误差 ≤`1e-4`；spot 与实际角分布积分一致 |
| Direct→HDR | 固定 Lambert/GGX fixture，关闭随机、曝光、tone map；比较真实 surface 对应浮点 target | 有限有效像素误差满足 `abs_error ≤ 1e-4 + 2e-3 × abs(reference)`；超出半精度有效范围的输入另测明确处理策略 |
| HDR 不截断 | 输出线性 `0.25/1/4/16` 的受控 fixture，读取曝光前 target | `4/16` 不被夹至 `1`；误差遵循实际 target 量化；再用负曝光验证显示变换前保留动态范围 |
| Punctual 衰减 | 固定正入射、同材质；屏蔽 cutoff 或将 cutoff 纳入 oracle，在 `r` 与 `2r` 采样 | 无限 point 模型的 radiance 比为 `4:1`，遵循上面的数值误差；有限源近场不得套此断言 |
| 采样/PDF | 对非 delta 分布积分，包含双面、掠射、极小源和非法形状边界 | 归一误差落入预先冻结的积分误差界；所有有效 sample 的 measure/PDF 一致，无 NaN/Inf |
| Stochastic 收敛 | 预先固定多 seed 及置信区间方法，对照同场景 reference | 均值偏差与区间宽度同时过门；样本不足记未验证，不能只用均值碰巧接近来通过 |
| 阴影与屏外覆盖 | 受控遮挡板移动、屏外 blocker、开关门、薄墙 fixture | 与该 provider 的 reference/声明近似比较；检测错误漏光、静态页误失效和动态页未失效，不能只看“变暗了” |
| 增量与恢复 | 单字段编辑、删除复用 slot、resize、device generation 变化、局部上传失败 | 相关 epoch/输出改变，无关缓存保持；失败不发布新 committed revision；恢复后重新输出有效像素 |
| 预算上限 | 强制 cluster/page/brick/AS/staging 容量不足 | 实际峰值不越准入 ceiling；命中已批准 fallback 或返回稳定错误，无静默截断/未初始化读取 |

误差统计同时提供 max、分位数和空间差异图；NaN/Inf、错误 generation 或非法读写直接失败，不允许被平均值掩盖。感知指标必须绑定曝光/显示变换，并辅以 scene-linear HDR 检查，避免 tone mapping 掩盖能量或高光错误。随机算法的时域画质另测，不以长时间平均图替代实际运动帧。

## 14. 当前静态源码观察与待验证缺口（2026-10-20）

本节来自 2026-10-20 的有限静态源码核对，核对时 HEAD 为 `6f82009ab`。仓库存在大量并行未提交改动，HEAD 不能单独标识本次读取的完整源码状态；本节不是冻结源码快照或运行时验证记录。本次整理不修改运行时代码，也不为文档交付启动编译、单测、GPU 图像或性能测试。已有实施改动及历史验证须按具体 commit、工作树差异和原始证据另行归属。

### 14.1 静态源码定位与待复核项

下列观察仅限于本次读取的符号和调用链，不是全仓库完备性证明；工作树继续变化后必须重新核对，再更新验收记录。使用符号定位，不依赖容易漂移的行号。

- `prism_render_app` 已有原生 lighting plan、GPU lighting pass、compute graph 和 presentation runtime 接线；但 `pkg/prism_render_app/src/frame.rs` 的 lighting composite 输出目前以 lighting surface/storage buffer 为主，未证明它写入实际 scene HDR color target 并被 display transform/present 消费。
- `prism_render_app` 不声明 `bevy_*` 依赖；`pkg/prism_render_scene/Cargo.toml` 仍声明多项 `bevy_*`（ECS、RenderApp/RenderGraph、PBR、mesh/material 等），与最终架构退出门冲突。
- `prism_render_scene` 与 `prism_render_app` 当前存在各自 lighting scene/resource 路径；尚无证据证明唯一 CPU authority、单向同步桥及 opaque shading 的最终像素 owner。
- 代码已有 contract、provider/recipe、trace、部分 cache/replay、cluster/area/shadow/IBL 等基建；模块/类型存在不代表运行时完整性。
- 定位点：`pkg/prism_render_app/src/frame.rs` 的 `RENDER_TARGET_FORMAT` 已是 `Rgba16Float`；`prism-lighting-final-output` 仍以 storage buffer 导入，所读 `prism-lighting-composite` 声明写入的是该 buffer；`pkg/prism_render_app/src/presentation.rs` 对 graph color 追加 display transform 并交给 present。浮点格式是 HDR 前置条件，不证明 lighting buffer 已写入该纹理，更不证明最终像素链已通过 GPU 验证。
- `pkg/prism_render_app/src/mesh_pipelines.rs` 的内置 `SpineMeshPipeline` 仍明确是 stand-in：位置输入和固定白色 fragment。它允许其它 `MeshPipelineProvider` 替换，因此不能推断所有自定义路径都缺材质；但也不能把内置路径当作已完成真实 per-pixel material/G-buffer 的证据。
- `pkg/prism_render_architecture/src/lighting/recipe_backend.rs` 已有 `SpecializedDeterministic` 的注册/分发；不能继续沿用“所有 direct backend 都未注册”的旧判断。`WorldRestir` 的枚举/测试出现不等于生产 GI 执行器已准入。
- `pkg/prism_render_app/src/lighting_gpu.rs` 已对超过 `MAX_LIGHTING_SURFACES = 1024` 的输入返回 `LightingGpuPrepareError::SurfaceCapacityExceeded`，并有容量边界及失败原子性的测试代码；本轮未执行这些测试，不作通过声明。固定 sample batch 仍不能作为任意分辨率真实可见表面完整支持的证据。
- `pkg/prism_render_app/src/lighting.rs` 与 `lighting_gpu.rs` 的直接光实现均出现 `albedo / π` 的 diffuse BRDF 归一化。CPU/GPU 公式相同只是静态一致性观察，不代表物理单位、area 积分或最终输出已正确；必须使用附录 G 的独立解析 oracle，不能仅以二者互相对拍作为正确性证明。

### 14.2 验证记录的使用边界

历史实施/验收文档中可能包含类型检查、lighting 单测、Software-BVH GPU 测试、recovery 故障与修复记录；这些必须按对应 commit、命令、原始日志和测试环境重新核对。本轮不复述未经当前源码复跑的具体通过/失败数量，也不将中断、磁盘不足或 skip 记录变成 PASS。

本轮新增证据仅为文档和有限源码读取。真实 GPU 最终 HDR 图像、shadow/virtual-page readback、HDR present parity、性能 P50/P95/P99 及跨 adapter lighting parity，均未在本轮验证。未验证不自动等于功能不存在，也不等于已满足验收门。

### 14.3 实施前必须逐项关闭的验证门

以下是执行路线的检查门，不是已经复现的当前缺陷清单。若对应能力已由并行工作完成，补齐可追溯证据后关闭该项，不重复建设。

1. 固定唯一 canonical scene owner 与 opaque lighting output owner；
2. 贯通 `scene → plan → direct/shadow/GI/reflection → HDR target → display transform → present/capture`，提供最终像素 readback；
3. 核对历史失败对应的当前测试状态，复现仍存在的问题并修复，不能以 outdated tests 或类型检查掩盖；
4. 验证 GPU recovery 中 buffer usage、generation/proof 和恢复后像素；
5. 完成最小生产 shadow provider 与 physical GPU 遮挡图像证据；
6. 建立至少一个可复现目标平台 benchmark，产出原始 P50/P95/P99 和 VRAM；
7. 迁出 `prism_render_scene` 对 `bevy_*` 的依赖，再拆除旧照明/PBR/render graph 生产路径。

## 15. 最终冻结项

1. Light System 的产品定义是 canonical scene + GPU scene + per-view planner + providers + signal reconstruction + HDR output + explain/evidence。
2. 作者语义、几何/材质查询、算法 provider、预算和输出变换分层；provider 不拥有场景真值。
3. 默认配置必须是有覆盖链、稳定预算且可解释的 profile，不以“打开所有高端算法”作为高质量定义。
4. 低端稳定 fallback 与高端 provider 并存，但各自有 capability、质量、内存与图像门。
5. 每个算法对单位、测度、偏差、时域稳定和 energy contribution 有书面合同与测试。
6. 允许破坏性更新；优先保证一个 owner、一条数据流、一个 HDR 像素闭环，不保留无期限兼容层。
7. 在物理 GPU HDR、恢复、图像和性能证据齐备前，系统状态只能称为在建/部分完成，不能称为 AAA 完成。

## 附录 A：推荐核心接口边界

```rust
trait CanonicalLightingStore {
    fn apply(&mut self, command: LightingCommand) -> Result<SceneDelta, LightingError>;
    fn snapshot(&self) -> Arc<CanonicalLightingSnapshot>;
}

trait LightingPlanner {
    fn build(&self, input: &LightingPlanInput) -> Result<FrameLightingPlan, PlanError>;
}

trait LightingProvider {
    fn manifest(&self) -> ProviderManifest;
    fn encode(&self, plan: &ProviderPlan, graph: &mut FrameGraphBuilder)
        -> Result<ProviderOutputs, EncodeError>;
}

trait ExecutionEvidence {
    fn record(&mut self, receipt: FrameReceipt);
    fn capture(&mut self, request: CaptureRequest) -> Result<CaptureId, CaptureError>;
}
```

具体 Rust 名称可按现有 crate 分层调整；不可变的是唯一 owner、输入 revision、plan 不可变、预算 admission、提交证明、可解释 fallback、scene-linear HDR 和 replay/evidence。

## 附录 B：关联文档

- `docs/prism_lighting_gi_design_v12_aaa_zh.md`：详细 domain/算法设计历史。
- `docs/prism_native_lighting_validation_acceptance_zh.md`：GPU/CPU 证据、skip/fail-close 与 recovery 验收规则。
- `docs/prism_lighting_gi_design_v5_implementation_zh.md`：实施历史和边界记录。

本文是当前产品目标架构与实施验收的主入口。关联文档若与本文冲突，以本文的 ownership、HDR pixel path、预算/证据和破坏性清理约束为准；算法细节仍须依据各 provider contract 单独审查。

## 附录 C：逐字段增量失效矩阵

本表是默认规则，provider 只能以可验证的更精确依赖收窄，不能忽略实际输入。`局部失效` 指 light/cell/surface/受影响投影范围，而非清空整个世界。历史可保留结构并降 confidence，不代表旧估计可无条件使用。

| 变更 | 必须更新 | Shadow 几何缓存 | Direct / reservoir | GI / reflection / probes |
| --- | --- | --- | --- | --- |
| Light 强度/颜色 | light radiometry epoch、重要性/distribution 权重 | 通常保留深度；更新重要性/预算 | 重算 target/权重；按 estimator 决定 reuse/reset | 标记受影响 radiance stale，按传播策略渐进更新；bake provenance 失效 |
| Light transform / direction | light spatial epoch、bounds、lists | 受影响投影/页失效 | 位置/PDF/visibility 重评估 | 受影响区域重照明，reflection radiance 失效 |
| Cone / source extent / IES / cookie | shape/profile epoch、sampling distribution、资源 revision | 投影/opacity 改变才重绘几何页；仅 radiometry 改变可保留深度 | sampler/PDF/target 改变；旧候选须重评估 | 对应空间辐射缓存失效 |
| linking / contribution mask | participation epoch、receivers/candidates | caster/receiver policy 改变时局部重建 | 过滤及历史成员资格失效 | 受影响 receiver/cache 的域贡献失效 |
| Caster transform / deformation / topology | geometry epoch、bounds、AS build/refit | 受影响 light-local/cell-local caster 页失效 | visibility/重投影受影响，不清空无关光分布 | 对应 trace/cache/history 局部失效；新拓扑不能仅 refit |
| Material BSDF / normal / roughness | material/closure epoch | 不改 opacity/displacement 时通常保留 | BSDF target、surface history 失效 | roughness/法线/材质相关 query 与 history 失效 |
| Material emission / opacity / displacement | emitter 或 visibility epoch、distribution/AS 元数据 | opacity/displacement 影响的页失效；纯 emission 通常保留 | 发光 proposal 或 visibility 重评估 | emission/遮挡影响区域更新，保留明确 stale 状态 |
| Environment / sky | environment radiance epoch、importance map | 若改变 sun light 则另发 LightDelta | environment proposal/target 更新 | miss radiance、IBL、相关 cache/history 更新 |
| Camera cut / jitter / DRS | view epoch、尺寸、motion/jitter contract | camera-dependent 请求变化；不自动抛弃所有 world 页 | cut reset；jitter 正确重投影；DRS 按 schema resample/reset | view history 按同样规则；world cache 可保留 |
| Exposure / output transform | exposure/output epoch、history scale metadata | 保留 | pre-exposed history 正确 rescale；不改物理灯能量 | scene-linear cache 保留；输出相关目标重建/重变换 |
| Provider / ABI / estimator version | schema/plan/history epoch | 按缓存 schema 兼容性处理 | 不兼容 history/reset，禁止旧 payload 重解释 | 不兼容 history/cache 重建或有版本迁移 |
| Cell unload / handle retirement | residency/generation、引用与完成证明 | 驻留页解除映射并延迟回收 | 指向旧 generation 的候选拒绝 | 依赖项失效，缺失 coverage 转批准 fallback |
| Device generation 改变 | 所有 GPU handles、资源、proof、PSO 状态 | 全 GPU 资源重建 | GPU 历史失效 | GPU cache/history 重建；保留 CPU canonical/baked 资产 |

每个 epoch 都要定义写入者、递增条件和消费它的 cache key。跨帧 coalesce 可以合并多次编辑，但 receipt 仍能还原最终 revision 及失效原因；验证时同时断言“相关缓存失效”和“无关缓存未失效”。

## 附录 D：最小真实垂直切片施工单

首切片选择一间封闭测试房、一个可移动 opaque mesh、已知 albedo/roughness 的材质、Directional/Point/Spot 和 Environment，单 view、单队列、固定 profile/seed。先做无影 direct 并留好 shadow 接口，避免把完整 GI/ReSTIR/虚拟页同时作为闭环前置。

| 顺序 | 必须交付 | 可检查证据 / 退出门 |
| --- | --- | --- |
| D1 唯一真值 | 选定 canonical owner；删双写；typed units、ID、delta、snapshot | 新增/改色/移动/删除只经同一入口；增量/replay 等价 |
| D2 可见表面 | 真实几何可见性、per-pixel surface/material、motion、coverage | 位置/normal/ID/材质 AOV；不以 synthetic sample 铺屏 |
| D3 GPU transaction | dirty ranges、ABI、generation、submission/completion、retirement | 单灯编辑只上传关联范围；失败不提交新 revision；slot 复用无 ABA |
| D4 无影 direct | 三种 mandatory punctual 灯与明确 Environment 路径，唯一 opaque 输出 owner | 选定 Lambert/GGX reference 的误差阈值；light-off 差分、衰减、方向/锥角符合合同 |
| D5 HDR/output | 浮点 scene color；单次曝光与显示变换；EXR/AOV 独立分支 | 线性值大于 1 能在 HDR readback 保留；present 输出和 capture 分支正确 |
| D6 失败/恢复 | resize、设备代际、OOM/拒绝、缺资源、重建 | 无未初始化采样/旧 generation；恢复后重新输出有效像素 |
| D7 证据与预算 | Explain、原始 readback、scene hash、配置/日志、帧与显存统计 | 实际 GPU 作业 fail-close；原始统计可复测，超额分配有 reason |

首切片不做：完整 bake 工具、area/emissive many-light、world GI、SSR、virtual-page shadow、透明/毛发/体积、跨平台性能领先声明。它们继续按 P3–P7 独立加入，不能因首切片通过就标记整套照明完成。

首切片的完成定义是 `author edit → canonical delta → GPU surface/material/direct → HDR texture → output/readback → evidence` 有一条可复现、无双 owner 的真实像素路径；随后优先加入 conventional shadow 遮挡场景，再做 area/emission 与 GI/reflection。实施排期只在首切片测得成本后估算，按 provider 风险和目标平台逐项调整。

## 附录 E：优化准入清单与工程顺序

本附录是实施和实验要求，不是已落地的优化列表。先固定正确性基线，再做单变量 A/B；任何优化必须同时报告收益、额外常驻/瞬态内存、画质差异及复杂度成本。

| 优先级 / 对象 | 拟实施优化 | 适用前提与风险 | 准入证据 |
| --- | --- | --- | --- |
| E0 上传与场景更新 | dirty-range 合并、有界 staging ring、按 epoch 跳过无变化数据 | 合并阈值不能令单字段编辑退化为常态全表上传；ring 复用等待 completion | 单字段/批量编辑的 CPU 时间、上传 bytes、分配次数；故障后 committed revision 不误前进 |
| E0 资源与录制 | 复用容量、scratch 与 bind groups；按生命周期做 transient alias | 不保留无上限高水位；不能跨仍在飞行的使用者复用 | warm steady-state 分配次数、VRAM 峰值、resize/recovery 重叠峰值、validation 错误为零 |
| E1 可见性与直接光 | light bounds 剔除、cluster 分桶、精确列表分批；再实验 exact/stochastic 交叉点 | 高 overlap 不得静默截断；列表构建与重建成本都记账 | 灯数/overlap/运动阶梯的 P50/P95/P99、overflow、噪声、重要灯遗漏率 |
| E1 阴影 | 静态页复用、局部 caster epoch、按屏幕贡献更新 | 光强改动不应无故清空深度页；形变和 alpha 变化不能漏失效 | 命中率、新绘制页、遮挡误差、动态响应延迟；池满时质量与上限均过门 |
| E1 着色执行 | 按真实 workload 评估 SoA/AoS、light/material 分桶、工作组尺寸 | 不承诺零分支；过细分桶可能增加 dispatch、排序和缓存成本 | 总 critical path、dispatch 数、CPU encode、带宽；多个 backend 分别评估 |
| E2 世界查询 | BVH/AS refit、局部 rebuild、分帧构建与 residency | refit 不能处理不兼容拓扑；长期树质量退化必须触发有预算重建 | 静态/变形/拓扑变化的 build 与 traversal 时间、scratch 峰值、miss 与画质 |
| E2 GI/反射重建 | 分辨率、ray 数、history 和更新率按重要性分配 | 降成本不能以失去屏外覆盖、增加拖影或隐藏关键贡献为代价 | 运动帧误差、disocclusion、漏光、时域稳定性和 history bytes 同时达标 |
| E2 Pipeline/cache | 离线枚举已批准变体、异步编译、版本化 PSO/shader cache | 变体数有上限；缓存失效和取消可恢复；不得首用时隐式同步等待无限任务 | cold/warm 启动、首次可见 hitch、变体数、磁盘/内存占用与缓存命中 |
| E3 异步与多视图 | 在真实后端具备能力时实验 compute/graphics 重叠，统一 view 配额 | 额外同步、带宽竞争、资源副本可能抵消收益；串行路径必须保持可用 | critical path 与 pacing 改善、queue wait、VRAM、副视图公平性；只比 pass 单项不算收益 |

优化决策记录至少包含：假设、适用输入范围、基线版本、唯一变更变量、测量方法、画质阈值、收益分布、额外复杂度、回退开关及保留/撤销结论。负收益实验也保留记录，避免后续重复试错。

默认推进顺序为 E0 → E1 → E2 → E3，但只有数据证明瓶颈属于对应项时才实施该优化。预算或图像门失败时先定位原因；不把某项优化当作通过正确性验收的必要前置，也不通过堆叠更多可选算法掩盖基础路径缺陷。

## 附录 F：发布证据包与完成定义

每个获准发布的 `provider × profile × backend` 组合生成一个版本化证据包；未验证组合显示为未准入，不从相近设备或枚举值推定支持。

| 证据项 | 必备内容 |
| --- | --- |
| 身份与环境 | 源码 commit；非干净工作树的 patch hash；场景/资产 hash；构建配置；OS、设备、driver、API、工具版本 |
| 输入与计划 | canonical snapshot/revisions、命令序列、provider/schema 版本、resolved capabilities、quality/预算、seed、相机路径、内外分辨率 |
| 图像与正确性 | scene-linear HDR readback、display/capture 输出、必要 AOV、reference、误差图、冻结阈值、随机测试置信区间与原始测量 |
| 性能与容量 | warm-up、样本数/测量区间、cold/warm 数据、CPU/GPU P50/P95/P99/max、critical path、VRAM 峰值、上传量、overflow/miss/hitch 归因 |
| 失败与恢复 | OOM/池满/设备代际/过期 revision/提交失败注入；稳定 reason；恢复后的像素与资源生命周期检查 |
| 可用性与边界 | inspector/Explain 操作任务、支持矩阵、已知近似/偏差、不支持输入的拒绝或批准降级策略 |
| 可复跑入口 | 精确命令与配置、必需 GPU 条件、输出索引和内容 hash；required GPU job 的 skip 必须导致准入失败 |

完成分三级登记：

1. 垂直切片完成：附录 D 的真实像素闭环通过，只覆盖该切片声明的灯型、材质、输出与设备。
2. Provider 准入：该实现的语义、图像、恢复、性能和容量门均通过，登记到支持矩阵；不得自动扩展到其它 provider 或 backend。
3. 整体系统完成：本版本承诺的 P0–P8 范围全部有证据，旧生产 API/registry 与禁止依赖已移除，产品工作流验收通过。只有完整矩阵达标才允许使用整体完成声明。

验收文档管理实际状态与原始证据；本设计文档管理目标与合同。两者通过 provider/schema 版本关联，不能用修改设计状态文字替代运行时验证。

## 附录 G：光照计算与输出基线

本附录是所有 direct、area、environment、GI 和 reference provider 共享的语义基线。provider 可以采用不同的近似或估计器，但必须声明它在哪一层改变了测量、可见性、采样或重建；不能通过改写字段名称掩盖物理量变化。

### G.1 量与符号

除明确标注外，所有颜色值均为 scene-linear RGB，照明计算使用 radiometric 量：`L` 表示辐亮度，`E` 表示入射辐照度，`f` 表示 BSDF，`L_o` 表示出射辐亮度，`n` 为接收面法线，`l` 为从接收点指向光源的方向。

Lambert 漫反射约定为：

```text
f_d(x, l, v) = albedo(x) / π
L_o,d(x, v) = albedo(x) / π × E_i(x)
E_i(x) = ∫_H L_i(x, l) × max(n·l, 0) dω
```

因此，输入字段若名为 `irradiance`，它表示已经完成入射方向余弦积分的 `E_i`，不能再次乘 `cos`；若输入字段名为 `radiance` 或 `intensity`，必须在 provider contract 中写明其测量和转换方式。ambient surface 输入默认是入射漫反射辐照度，不是已经乘过 BRDF 的出射颜色。

### G.2 解析光源的最小约定

- Directional：若作者参数定义为垂直于光线的 irradiance `E_perp`，则接收面贡献为 `E_i = E_perp × max(n·l, 0)`；若参数定义为入射 radiance，则按半球积分合同计算，二者不得混称为同一个字段。
- Point：对各向同性点光，光强 `I` 使用 candela 语义，未遮挡接收面为 `E_i = I / r² × max(n·l, 0)`。有限距离 cutoff、衰减 profile 或单位换算必须进入 oracle；不能把有限源近场场景套用无限点光的比例断言。
- Spot：在 point 的 `I / r²` 基础上乘已归一化的角度 profile `S(θ)`，并乘 `max(n·l, 0)`；内外锥、边缘平滑和 profile 的归一化必须在光源 contract 中固定。
- Finite area：若面光源表面出射 radiance 为 `L_e(y, -ω_i)`，接收点的入射辐照度为：

  ```text
  E_i(x) = ∫_A L_e(y, -ω_i) × V(x,y)
           × max(n_x·ω_i, 0) × max(n_y·(-ω_i), 0) / |x-y|² dA_y
  ```

  单面源只在发射侧有效；双面源必须显式声明是否对两侧使用相同 radiance。不能用“面积 × radiance”直接当作总 flux，方向余弦、立体角和源侧性必须保留。
- Environment：环境 radiance 通过 `E_i = ∫_H L_env(ω) × max(n·ω, 0) dω` 进入漫反射；天空、环境贴图、太阳盘和雾/大气散射若拆成多个 provider，必须登记各自的能量归属，避免太阳既作为环境又作为 Directional 被重复注能。

### G.3 采样、PDF 与 BSDF 组合

面光源按面积采样 `y ~ p_A(y)` 时，单次直接光估计器必须包含 `1 / p_A(y)` 及上式中的几何项；按立体角采样时则使用 `p_ω(ω)`，不能把面积密度直接与立体角密度相加。MIS 只能组合相同测度下的 density；离散/ delta 光源记录的是离散 probability mass，不把它伪装成连续 PDF。

BSDF 估计器和光源估计器各自只应用一次 cosine 与 BSDF。若某个 provider 已输出 `f_s × L_i × cos` 或已经输出最终 `L_o`，下游不得再次除以 `π`、再次乘 diffuse BRDF 或重复应用 cosine。透明、毛发、体积和次表面等非 opaque consumer 必须另定义测量与归一化，不得自动复用 Lambert opaque 公式。

### G.4 HDR 合成与显示输出

所有直接光、间接光、发光、反射和环境贡献先在 scene-linear HDR target 中求和；曝光、tone mapping/display transform 只能在明确的输出边界执行一次。禁止在 lighting buffer、GI history 或 provider intermediate 中提前 clamp 到 `[0, 1]`，除非字段合同明确是 LDR mask 或权重。HDR capture 应保存曝光前 scene-linear 数据；显示截图应标记曝光和 display transform 版本，二者不能互相替代。

### G.5 独立正确性验算

CPU 与 GPU 对拍只证明两条实现相互一致，不能证明它们共同符合物理合同。每个 provider 至少需要三类互相独立的证据：

1. 解析 fixture：点光、方向光、均匀 Lambert 面光、受控 spot 的闭式结果与单位比例。
2. 高精度独立积分：对 area/environment 等没有简单闭式解的场景，用独立数值积分器或 reference path 测量，并固定采样/停止条件。
3. 端到端 HDR 证据：真实可见表面经过 material、visibility、lighting、composition 后读取最终 scene-linear target；同时检查 NaN/Inf、能量重复、提前截断和输出变换次数。

任何一类证据缺失都只能标记为 `UNVERIFIED` 或 `PARTIAL`。CPU/GPU 公式同步修改时，必须先更新独立 oracle 和误差阈值，再更新两端实现，避免共同错误被“对拍通过”掩盖。
