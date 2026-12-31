# Prism 次时代 AAA 光照 / GI 系统设计 v21

> 日期：2026-10-21。状态：生产架构、实施次序与验收合同；不是功能完成或性能达标声明。
>
> 范围：Light、材质表面、Direct、Visibility/Shadow、GI、Reflection、Temporal、HDR、自动质量、作者工作流、资源恢复和验证。
>
> 技术方向：Prism 原生渲染，不以 Bevy 作为生产依赖；允许破坏性 API 更新。
>
> 设计关系：本版统一并替代 v20 的规范性决策；v20 保留作历史评审基线。当前实现事实仍以 [M1 实施状态记录](prism_native_lighting_m1_implementation_status_zh.md) 及随后带证据的更新为准。
>
> 输入参考：用户提供的《Prism 次时代光照 / GI 设计 v3.1》、仓库 v20 设计稿、2026-10-21 的 M1 状态记录，以及附录中的官方产品/SDK资料。该设计不复制私有实现、不承诺竞品等价。

阅读导航：[决策摘要](#0-决策摘要) · [产品参考](#2-优秀产品的机制与-prism-取舍) · [架构](#4-系统总架构与责任边界) · [Light](#5-light-一级系统) · [画面主链](#6-从场景到像素的渲染合同) · [GI](#8-gi-与-reflection) · [性能](#10-性能与自动质量) · [工作流](#11-作者体验与易用性) · [迁移](#14-破坏性实施路线) · [验收](#15-质量、性能和生产准入)

## 0. 决策摘要

Prism 需要的是完整的辐射生产系统，而不是只新增灯组件或 `LightingPlugin`：系统必须从可编辑、可追踪的光源语义出发，经同一帧的真实相机、材质和几何，得到可回读的 scene-linear HDR 像素，并能在目标设备预算、资源压力和故障恢复下保持可解释。

```text
Authoring / Import / Runtime edits
  -> LightScene + MaterialScene + GeometryScene + EnvironmentScene + ViewScene
  -> validated immutable frame snapshot + stable identity maps
  -> capability / quality / residency-aware RadianceFramePlan
  -> real per-view visibility + opaque surface/material + depth + motion
  -> direct-light candidates + visibility/shadow
  -> diffuse GI + specular/reflection (explicit path ownership)
  -> per-signal temporal reconstruction
  -> scene-linear HDR composition + transparent / volumetric extensions
  -> exposure + upscale + display transform + present / capture / readback
  -> diagnostics + workload evidence + replay
```

### 0.1 已冻结的系统决策

1. `LightScene` 是灯语义唯一权威。GPU SoA、灯候选、reservoir、shadow page 和 emitter table 都是带 revision 的派生数据，不能写回或形成第二份真值。
2. 生产 opaque 主链采用“先写真实 surface，再逐像素 evaluate lighting”。Surface encode 不评价灯，不注入隐式 ambient；透明路径可以 forward，但必须消费同一份灯快照、visibility 和计划。
3. 每个 view 都有稳定身份、独立 target/history 和完整矩阵；多相机不得合并可见工作或借用任意相机。缺关键数据时 fail closed 并诊断，不能用 identity/白材质冒充成功。
4. 先交付正确、可读回的 direct + conventional shadow + HDR 闭环，再扩展 many-light、GI、reflection、virtual shadow 与高级 cache。算法模块存在、shader 编译或命令提交不是像素正确性证据。
5. Screen、probe/cache、world trace、hardware trace 是各有覆盖边界的 provider。任何 fallback、能量域和历史复用都必须有明确合同；`confidence` 不是重复能量的证明。
6. `RadiancePlanner` 只负责策略、预算、资源 reservation 和不可变计划；provider 拥有各自内部 cache/reservoir/page。禁止把所有算法和资源塞进一个 God Object。
7. 自动质量优化的是满足目标质量前提下的帧时间/显存/带宽；不许为了短期帧时静默丢灯、复用失效缓存或给黑区补假 ambient。
8. AAA 是图像质量、时间稳定、内容覆盖、规模、作者效率、运行可靠性和证据的联合准入，不是某个算法名称、灯数或一次 demo。

### 0.2 完成定义

生产准入必须至少具备：真实场景与相机 → per-view 可见工作 → 真实 opaque 材质/纹理求值 → GBuffer → direct/shadow → HDR target → GPU readback/reference 对照；随后完成 GI/reflection/temporal/HDR、resize/recovery、压力测试、稳定的 P50/P95/P99 与旧生产路径删除门。没有实际 GPU 与 workload 证据的目标一律标为 `Planned`、`Experimental` 或 `Unmeasured`。

## 1. 产品目标、边界与质量等级

### 1.1 产品目标

- 支持可组合、单位明确、代际安全的多种灯，并具有稳定的创建、编辑、查询、删除、导入、烘焙、诊断和回放工作流。
- 支持高质量 opaque PBR 主链，兼容 stylized/非物理材质通过显式 closure/profile 扩展，而不是暗中改物理单位。
- 覆盖 direct light、可见性/阴影、间接漫反射、间接镜面、时域重建和 HDR 输出；各信号拥有独立预算、history、诊断和 fallback。
- 从集显/便携设备到高端 GPU 都可运行；硬件 ray tracing、bindless、mesh shader、async compute 等只作为能力 provider，不是语义正确性的前置条件。
- 支持小场景、开放世界、多视口、离线 capture 和编辑器交互，不以单一 demo 的假设限制基础层。
- 以原始 GPU 回读、AOV、误差、时间序列、资源统计和可复现 plan 证明质量，而非仅靠截图或主观观感。

### 1.2 不属于 Lighting Core 的事项

玩法规则、网络权威、物理交互、任务/关卡业务、项目管理和资产 Cook 实现不进入照明核心。Lighting 只定义输入能力、asset revision、流式驻留与诊断合同；编辑器负责调用这些接口。

### 1.3 能力状态与 profile

每种 `light class × material closure × visibility provider × GI/reflection provider × content class` 单独声明 `Supported / Approximate / Unsupported`，并给出约束、错误预算与 fallback。一个枚举或 UI toggle 不算支持。

Profile 是目标策略，不硬编码成 GPU 型号：

| Profile | 用途 | 决策重点 |
| --- | --- | --- |
| `Interactive` | 编辑器、开发机、实时交互 | 低延迟、稳定响应、预算可预测；允许明确标注的近似 |
| `Balanced` | 默认游戏运行 | 质量/帧时平衡，按设备与 workload 选择 provider |
| `Cinematic` | 高品质实时 | 更高内部质量和更长 warm-up；受 VRAM/功率硬限制 |
| `ReferenceCapture` | 离线/截图/回归参考 | 收敛、可追溯、固定场景与 estimator；不保证实时帧率 |

Profile 只是意图输入。最终有效 plan 还依赖 device capabilities、场景密度、view、材质、预算、资源驻留和历史成本；UI 必须解释实际选中的方案及偏离原因。

## 2. 优秀产品的机制与 Prism 取舍

借鉴对象的价值是揭示系统边界和失败模式，不是把产品标签贴到 Prism 上。官方资料当前说明：Lumen 先做 screen trace，再使用更可靠的后续表示，并明确 surface cache 覆盖缺口会导致间接光/反射问题；VSM 通过按需 page、cache 和失效控制高分辨率阴影；MegaLights 将成本从逐灯求值转为固定采样预算，但像素光照复杂度会转化成噪声/降噪压力；RTXDI 集成由应用提供材质、场景、trace、GBuffer 和图形 API 桥接；Unity APV 将大场景光照数据拆分为磁盘到 CPU、CPU 到 GPU 的流式阶段。详见附录 A 的官方来源。

| 参考机制 | 吸收的原则 | Prism 的落地边界 |
| --- | --- | --- |
| Lumen：多种 scene representation、screen 路径与可靠后备、coverage 可视化 | 多表示系统必须可见、可测、可回退；coverage 和适配限制是产品能力的一部分 | 不复制私有 scene representation，不依赖 Nanite；screen 命中不可伪装成世界完整性 |
| Virtual Shadow Maps：receiver demand、按需 page、缓存与失效 | 预算、dirty caster、page age、eviction 和 fallback 都属于 shadow system | 先用 conventional shadow 建正确性基线；virtual page 是后续 provider，不假设八类灯成本相同 |
| MegaLights：importance sampling 与固定每像素样本 | many-light 可把线性灯数成本转换成采样方差；需按 overlap/采样质量做诊断 | 保留解析/clustered 与 stochastic 两条可比路径，由测量确定 crossover；不能将固定 sample 数称作恒定质量 |
| RTXDI / ReSTIR：时空 reservoir 重用与应用侧深度集成 | sampler 可复用，但材质/场景/GBuffer/trace/身份映射必须由 renderer 正确提供 | SDK 或算法不是 plug-and-play；provider 接口必须携带 current↔previous identity、proposal 与 bias 语义 |
| Unity APV：空间 probe、烘焙、scenario、流式与诊断 | 静态/低频 GI 可作为经济后备；CPU/GPU/磁盘驻留是不同资源层 | probe 不是动态 GI 和镜面真值；过期 bake、薄墙漏光和流式 warming 要显式展示 |
| AMD GPUOpen 等时域重建方案 | 输入 motion、depth、variance、mask 与曝光域需成组设计 | 每信号独立 history/provider；不把 denoiser 当修复错误上游数据的万能滤镜 |

只采纳可由公开机制、实验或本仓库合同支撑的工程模式。任何具体竞品耗时、质量档参数和版本能力都不是 Prism 的实测证据。

## 3. 质量指标与内容支持合同

### 3.1 质量是多目标约束

每个 profile/workload 必须声明以下指标中的适用项：

- 空间误差：线性 HDR AOV 差异、相对/绝对误差、结构/感知图像度量、边缘/高光专用门槛。
- 时间误差：稳定区域闪烁、重影长度、camera cut 恢复时间、历史拒绝率、动态物体光照延迟。
- 光能归属：direct/indirect/emission/环境分项，white furnace、Cornell box、单位/距离曲线与 estimator 偏差。
- 性能：GPU critical path、分 pass GPU 时间、CPU prepare/record、P50/P95/P99、shader 冷热启动、整帧预算。
- 资源：峰值 VRAM、resident/committed/retired-pending、带宽/上传、缓存 age、池耗尽和回收延迟。
- 可靠性：resize、DRS、multi-view、资产流式、设备丢失、提交失败和 capture 取消后的一致性。

像素级亮度不作为“降级单调”的定义。减少样本、阴影或改变 estimator 可使局部像素变亮；降级门槛衡量成本、能量归属、图像误差和时间稳定，不能伪称每个像素都单调变暗。

### 3.2 内容能力矩阵

导入器、材质和几何生产者必须说明 static mesh、skinning、WPO/deformation、植被薄片、alpha-test、双面材质、透明/折射、头发、水、体积、粒子、大世界和离屏 capture 对以下数据的支持程度：surface closure、UV/texture、motion、shadow caster、ray representation、GI cache、history identity。不能完整支持时应发出可定位的结构化诊断，并按 profile 拒绝、近似或回退。

## 4. 系统总架构与责任边界

### 4.1 数据流

```text
Authoring plane
  LightIntent / MaterialIntent / EnvironmentIntent / QualityIntent
          │ validate + publish
          ▼
Semantic scene plane
  LightScene / MaterialScene / GeometryScene / ViewScene / BakeScene
  revisions + identities + change journal + source provenance
          │ freeze
          ▼
Planning plane
  capabilities + workload + residency + quality goal + telemetry
  -> immutable RadianceFramePlan + reservations + explain trace
          │ prepare + execute
          ▼
Execution plane
  GPU Scene -> per-view surface/depth/motion -> direct/visibility/GI/reflection
  -> signal reconstruction -> HDR/output/capture
          │ acknowledge + diagnostics
          └-> completed revision, timings, quality and failure evidence
```

### 4.2 所有权表

| 数据 | 唯一权威 owner | 派生/消费方 | 禁止事项 |
| --- | --- | --- | --- |
| 灯意图、单位、mobility、revision | `LightScene` | importer、light GPU producer、baker、sampler | GPU cache/provider 写回改变语义 |
| 材质 closure / 参数 | `MaterialScene` / Material IR | surface raster、ray hit、reference renderer | raster 与 trace 使用不相干 BRDF 版本 |
| 几何实例和实体身份 | GeometryScene / GPU Scene 对应的稳定句柄 | visibility、surface、BVH、cache | frame-local index 跨帧冒充身份 |
| view/camera、target 与 motion 约定 | `ViewScene` / Temporal contract | 每个 per-view provider | 匿名 global history 或任意 camera fallback |
| provider 选择、预算和质量降级 | `RadiancePlanner` / QualityController | graph executor 与 provider | provider 私自扩预算或暗中换算法 |
| cache/page/reservoir 内容 | 对应 provider | provider pass 与诊断 | Planner 直接改内部存储布局 |
| GPU 资源提交和退休 | resource coordinator / render driver | 全部 provider | 销毁仍被在途命令引用的资源 |
| 显示域变换 | output coordinator | exposure / upscale / display provider | 材质/灯 shader 私自 tone-map |

这些是逻辑责任边界，不要求为每个概念立刻新建 crate。先建立可测试的 Rust/WGSL 合同，再根据依赖、编译时间、owner 和 ABI 变更频率拆包。

### 4.3 单帧不可变事务

`RadianceFrameToken` 至少包含 frame、scene/light/material/geometry revision、device generation、shader/ABI digest。`ViewToken` 增加完整 camera identity/generation、target identity/generation、view extent、surface profile、history epoch 与 output target。资源、上传、draw、dispatch、readback 必须验证匹配 token。

生命周期为 `Freeze -> Validate/Plan -> Reserve/Upload -> Record -> Submit -> Acknowledge -> Retire`。提交不等于 GPU 完成；只有有效 submission proof 才能推进已上传/已执行水位，资源必须等 fence/completion 后回收。CPU publication 失败保留上一有效快照；GPU 提交后的失败以新 plan 恢复，不谎称回滚已发生的 GPU 工作。

## 5. Light 一级系统

### 5.1 对外生命周期和 API 形态

作者面对意图对象与事务式编辑，而非 GPU 数组、bind group 或 renderer 私有索引。API 示意（命名为设计提案，不代表当前仓库已实现）：

```rust
let key = lighting.lights().create(
    LightIntent::spot()
        .candela(1_500.0)
        .cone_degrees(18.0, 27.0)
        .temperature_kelvin(4_500.0)
        .shadow(ShadowIntent::Auto),
)?;

let report = lighting.explain(&view, &workload);
```

`LightIntent` 是命令/构造器；持久化和运行时语义仍落到唯一 `LightRecord` / `LightScene`。公共 handle 应保留场景 lineage、slot、generation 和 incarnation identity。旧 index-only handle 可破坏性移除或封闭为显式局部索引，不允许继续承担跨帧身份。

事务 API 至少支持 create、atomic batch edit、remove、read-only query、validate、publish、checkpoint/replay。错误需区分 invalid value、unsupported capability、asset pending、capacity pressure、stale identity、publication conflict 和 device loss。非法输入默认拒绝并给字段路径，不默默 clamp 到看似正常。

生命周期：

```text
Registered -> Editable -> Validated -> Published(revision) -> Frozen(frame)
          -> Derived -> Uploaded -> Submitted -> Acknowledged
Editable -> Tombstone -> no-new-reference -> GPU retirement -> reclaim
DeviceLost -> retain semantic snapshot -> recreate at new generation
```

### 5.2 灯语义：形状、单位、修饰、mobility 正交

正交轴为 `shape × emission unit × modifier × mobility × contribution policy`。修饰包含色温/IES/光函数/源尺寸/barn doors/light linking 等；policy 包含 direct、shadow、diffuse/specular indirect、volume 和 visible-emission 参与规则。一个修饰器要声明影响发射、proposal/PDF、visibility、bake 中哪些环节，防止最终 evaluate 与 sampler 不一致。

| 灯类 | 必须定义的发光/采样 | 必须定义的 visibility/支持证明 |
| --- | --- | --- |
| Directional | lux、传播方向、理想 delta 与有限角盘分开 | cascade/virtual clipmap/trace 适配；角盘半影和边界测试 |
| Point | candela 或 lumen + angular profile；逆平方及近场策略 | cube/conventional/trace；面接缝、near plane、范围窗口 |
| Spot | candela 与内/外锥角；IES/profile 积分与采样一致 | perspective projection、锥边界、IES 与阴影测试 |
| Rect | 尺寸、单/双面、角分布、barn doors；LTC 标 approximate | sampled visibility 或已验证代理；近场、掠射、非均匀尺寸 |
| Disk | 面积/椭圆规则与正反面发光 | sampled/代理的精度声明；退化和非均匀缩放 |
| Capsule | 半径/长度/端帽及发光分布 | 线段/双球若使用必须标近似；短长度连续性和遮挡 |
| Sky/Environment | 资产、旋转、色域/编码、solid-angle importance distribution | sky visibility/probe occlusion 与 ambient/bake 防重复 |
| Emissive geometry | 材质辐亮度、世界面积、纹理功率、triangle identity | opacity/deformation/拓扑版本；camera-visible 与 illumination 分账 |

八类灯语义可统一管理，但其 direct、shadow、bake、GI 支持不自动等价。明示 Lumen/VRAD/IES 等输入的来源、光谱/光效假设、转换版本和单位 provenance。RGB 颜色不能单独决定 photometric 与 radiometric 的精确换算；转换需要光谱/光效假设或显式 artistic mode。

同一个发光体被显式 Light 和 emissive mesh 双重表示时，要求共享 emitter identity，并选择唯一直接采样 owner 或有数学依据的 estimator 组合；不能因灯表与材质表不同而重复发光。

### 5.3 Mobility / 修改与失效

- `Static`：允许 bake/cache；编辑仍增加 revision 并使依赖范围失效，名称不等于永不变更。
- `Stationary`：可缓存几何/不变项；光源位置、方向、尺寸和相关材质改变触发对应依赖失效。
- `Dynamic`：按字段脏区增量更新；仅色彩/强度变化不应无理由重画纯深度 shadow page。

变更以 field mask + monotonic revision/journal 表达；journal 溢出、restore 或 schema 变化时退回完整 snapshot，不丢修改。跨帧表索引更新必须产生 current↔previous identity map；不存在或身份不匹配时 reservoir/history 明确 invalid。

## 6. 从场景到像素的渲染合同

### 6.1 Per-view 相机和队列

相机合同包括 view/target identity 与 generation、jitter/non-jitter projection、current/previous view/world/clip 矩阵、camera-relative origin、near/far/depth convention、viewport origin/extent、render/output extent、exposure/pre-exposure、cut epoch、validity 和 view kind。

Visibility extraction、queue、surface target、draw recording、lighting、history 和 readback 贯穿同一个 view identity。一个实体的完整 generation-safe identity 才能关联相机与 culling record；不同 view 的 work 不可 union 后以同一套矩阵绘制。缺 view 时跳过并记录 `NoValidView`，禁止 identity camera。

### 6.2 Opaque surface 与材质闭包

默认目标是 deferred opaque：`SurfaceEncode` 只写当帧 surface 数据，`LightingEvaluate` 才读取表面逐像素计算灯光。小型 forward-only 场景可作为受限 profile，但必须运行同样的 canonical light/material/visibility 语义，且不得形成长期双真值。

首个 compact PBR profile 的逻辑数据为 base color/AO、normal/roughness/metallic、emission、surface metadata、depth 和 motion。仓库 v20 提出的候选四 MRT/独立 motion 是待格式能力、attachment 上限、带宽和图像误差实测的基线，不可在测量前写成跨设备最优解。生产上禁止存储高精度 world position 作为默认冗余；使用 depth 与 view transform 重建，再以 camera-relative/split origin 处理大世界精度。

材质闭包必须在 raster 与 trace/reference 间共享参数定义及版本：baseColor、roughness、metallic、normal/tangent、AO 语义、emission、alpha/opacity、双面、clearcoat 等。实际贴图采样、UV/derivative 与变形位置必须进入像素计算；一个 material ID 或 CPU 示例表不能代替逐像素材质闭包。复杂 closure 通过 capability/profile 支持矩阵增加，不伪装为默认 PBR。

Opaque surface encoding 不读灯表、不写 lit color、不添加常量 ambient；surface 无效像素写明确 invalid。AO 仅用于声明支持的间接遮蔽近似，不全局乘 direct 并重复 trace visibility。

### 6.3 Direct lighting 正确性与规模扩展

首条正确性路径支持 directional/point/spot analytic direct，与 CPU oracle 交叉验证；逐像素从同帧 GBuffer 重建 surface、PBR、view vector、visibility 和光源值。有限光源近场、衰减窗、source radius、单位换算均版本化。灯候选溢出必须有计数、排序和明确策略，禁止静默截掉重要贡献。

扩展采用双路径、按 workload 测定 crossover：

| 场景区间 | 候选执行策略 | 主要风险/观测量 |
| --- | --- | --- |
| 少量高重要灯 | 解析/clustered 精确 evaluate | cluster 溢出、tile divergence、重复 BRDF |
| 灯量增加、重叠仍低 | tiled/clustered 候选 + 保守 fallback | 构建成本、候选冗余、局部最坏像素 |
| 高灯重叠/面积灯占优 | importance sampling / reservoir provider | estimator bias、样本偷取、variance、denoise blur/ghost |
| reference/capture | 高采样或离线路径 | 收敛时间、reference 材质/光源语义一致性 |

报告总灯、可见灯、每像素有效 overlap 的分布与 P95/P99、candidate entropy、采样频率、reservoir age、偏差模式、visibility reuse、variance 和图像误差。仅报告 4096 总灯而不测 overlap 不能证明 many-light 可扩展。

### 6.4 帧图与信号归属

```text
Scene/light/material uploads ──────> light/emitter candidates ───┐
View + geometry ─> depth/surface ─> motion ───────────────────────┤
                   ├─> shadow/page demand -> visibility ──────────┤
                   ├─> GI/cache updates ──────────────────────────┤
                   └─> screen hierarchy/reflection ───────────────┤
       candidates + surface + visibility -> direct raw/reconstruct ┤
       surface + GI providers -> diffuse indirect/reconstruct ─────┤
       surface + reflection providers -> specular/reconstruct ─────┤
       emission + direct + indirect -> opaque scene-linear HDR ────┘
       HDR + transparent/volume -> scene HDR -> exposure/upscale/display/present
```

主要辐射域按以下方式追踪，并在 capture/AOV 可单独查看：

```text
L_out = L_emission + L_direct + L_indirect_diffuse + L_indirect_specular
```

这是归属分类，不强迫 direct 项内部一定分漫反射/镜面；但所有实现需能解释一次光源连接、环境直达和多次反弹被哪条路径计入。SSR 读取明确的 pre-reflection scene color，不得读写最终反射结果造成递归反馈。

## 7. Visibility / Shadow 系统

Visibility 是独立 provider 合同，返回 `visibility / hit-distance / representation / revision / age / validity`，不私自补充辐射。任何 shadow provider 都要声明 light class、caster 内容、filter、penumbra 与内存/时间预算的支持矩阵。

| Provider | 适用与顺序 | 约束 |
| --- | --- | --- |
| Conventional shadow | P0 correctness baseline：directional cascade、spot map、point cube/等价投影 | bias、过滤、接缝、页/分辨率限制有 oracle |
| Virtual shadow pages | 大世界/高密度 caster 的后续按需 provider | virtual address、feedback、page pool、dirty caster、age、eviction、coarse fallback 一体设计 |
| Software/hardware trace | 面积软影/通用世界可见性能力 provider | 统一 opacity、geometry revision、ray bias、异步/硬件能力边界 |
| Screen contact | 小尺度补充 | 不能作为离屏/背面阴影权威，也不与已解析 contact 重复 |

Page request 至少带 light incarnation、projection/clipmap epoch、virtual address、receiver domain、importance/deadline、caster revision 和 budget owner。caster 的 transform、bounds、alpha、WPO、skinning、LOD 变化可使区域失效；纯光色变化不一定需要重绘深度。stale page 只有在有效版本与有界误差允许时才能消费，并记录 age。

池耗尽时优先策略是可解释的 coarse page、低优先级阴影暂缓或选择经批准的 trace/conventional fallback。移除阴影会改变画面，必须由 profile 授权并在 `explain`/telemetry 报告；不能悄悄把光照漏进来。

软影采样/滤波成本要按 source extent、pixel footprint、距离、overlap 与噪声实测。PCF/PCSS/LTC/SMRT 类名称本身不代表面积光的准确性。验收包括薄墙、近接触、自阴影、掠射、cascade/page 边界、移动遮挡体、变形 caster、池压力与快速 camera motion。

## 8. GI 与 Reflection

### 8.1 表示 provider 与能力边界

| Provider | 主要作用 | 不得隐瞒的限制 |
| --- | --- | --- |
| Baked lightmap / probe bricks | 静态/低频漫反射、低成本 runtime fallback | bake dependencies、scenario、stale state、漏光、空间覆盖、dynamic contribution 必须可查 |
| Screen-space GI/reflection | 可见表面的细节/短路径低成本补充 | 屏幕外、背面、遮挡历史缺失；不得拉伸边缘伪造世界结果 |
| Dynamic probe/radiance cache | 动态低频漫反射、空间/时间复用 | 更新延迟、thin geometry leakage、relocation、stale age 与驻留成本 |
| Software world trace | 通用离屏路径和 visibility fallback | BLAS/TLAS 构建更新、alpha/skinning/deformation 与 BVH 内存成本 |
| Hardware trace | 高能力设备的几何/材质命中 provider | optional capability；不得改变 canonical semantics 或禁用通用 fallback |
| Reflection environment/planar | 粗糙镜面 fallback 或专用平面 | source revision、roughness domain、capture cost 和双计风险 |

Screen-first 可用于采集便宜细节，但 miss/off-screen/behind-surface 后必须走有 coverage/validity 的后续表示。World representation 和 screen representation 应提供 coverage、mismatch、stale、miss、warming 可视化；缺 coverage 必须表现为 diagnose-able fallback，而不是黑色、漏光或假环境光被静默接受。

### 8.2 估计器与重复能量

间接光路径将直接光源连接排除，避免 indirect 再次加上 direct。环境直达与经反弹环境单独记账。默认优先使用互斥路径选择：对每个贡献事件选一个有效 provider，按 miss/coverage 切换到后备。若要相加多个 estimator，必须给出共同积分域、proposal/PDF/measure、去相关或 MIS 证明、偏差和 reference 测量。

`confidence` 可用于有效性、方差或 fallback policy，但单独不能证明混合 estimator 无偏，也不能证明能量不重复。Reservoir 要记录 sample domain、identity、target/proposal density、weight、有效 M、age、visibility reuse、bias/clamp mode 与 estimator version；身份或依赖不匹配即拒绝重用。

### 8.3 Probe/Bake 资产合同

Baked data 持有 schema/version、scene/material/light dependency hash、baking set、lighting scenario、streaming cell、probe encoding、relocation/validity、sky occlusion、residency 和 bake revision。Bake 工作流要有预检、增量依赖、取消、checkpoint、进度、过期检测和原子发布；失败时保留上一有效结果并显式标 stale。

将驻留拆为磁盘→CPU 与 CPU→GPU 两级；各级有独立预算、队列、优先级和 diagnostic。相机移动时只保证已发布且有效的 brick 可采样；未加载/未暖机时走显式有效后备，不读未初始化页。间距、brick 尺寸、SH/方向编码和压缩由内容/profile 与实测决定，不固定“一米 probe”覆盖全部世界。

### 8.4 Reflection 与复杂介质

按 roughness、footprint、view coverage、材质 closure、scene capability 与成本选 screen/world/cache/environment provider。roughness 越低，对几何、反射方向和 temporal mismatch 越敏感，需独立金样。透明/折射声明所读取的 scene color、厚度/IOR 假设与排序合同；volume 有独立 scattering/transmittance 和 froxel/history；hair/water/SSS 是扩展 closure/provider，opaque PBR 通过不代表这些功能自动完成。

## 9. Temporal、曝光和 HDR 输出

### 9.1 统一时域输入

共享 `TemporalInputContract`，至少含 current/previous matrices、viewport/extent/jitter、motion convention、depth/reverse-Z decode、surface/instance/material identity、deformation previous state、reactive/transparency/emission masks、pre-exposure、camera cut、DRS、projection change 和 history reset reason。

Motion 定义、像素坐标、jitter 去除和不同分辨率映射由机器可测的 ABI/数学测试固定；不能让每个 denoiser 自己猜。没有 previous deformation 时显式 invalid，不能输出假零 motion。

### 9.2 独立 history 与误差治理

DI reservoir、shadow temporal、diffuse GI、specular、volume 和 final upscale 各自拥有 history schema、variance、age、rejection 与 debug view。共享输入合同，不共享没有 signal identity 的颜色历史。history key 绑定 view/target/provider/schema/extent 和相关 scene epochs。相机 cut、身份映射失败、重大材质/几何 revision、schema 变更或不支持的 DRS resize 要正确 reset。

Denoiser 输出 raw/filtered 双路、variance 与 rejection 诊断；clamp、firefly rejection、history cap 都视作有偏策略并进入 capture。自动质量不能用更强 blur 隐藏 raw estimator 的质量回归。

### 9.3 Scene-linear 与 Display contract

内部工作空间、scene-linear/pre-exposed 标记、曝光域、参考白、输出 primaries/EOTF、display peak/black、swapchain colorspace、metadata、transform version 均需声明。Exposure 只在约定合成点应用一次；显示变换和 tone/gamut mapping 与材质照明分离。HDR10/scRGB/SDR 依平台真实 capability 协商，不能只切换一个 `hdr: bool`。

Capture 区分 scene-linear EXR/AOV 和 display-referred image，并保留色彩元数据、输出 transform 与曝光参数。窗口切换显示器可能更新 display epoch 并重建 output pipeline，不应无关地清空全部 GI 世界缓存。

## 10. 性能与自动质量

### 10.1 成本账本

成本至少以向量而非单一 ms 管理：

```text
Budget = { GPU critical-path time, CPU prepare/record, VRAM peak,
           memory bandwidth, upload bytes, ray/sample count, dispatch/draw count,
           history age, cache/page work, quality error }
```

计时分开记录各 pass、GPU critical path、async 重叠、CPU 工作和整帧；异步任务的 duration 不可直接求和当 critical path。分别跑 shader cold/warm、固定档/auto、DRS off/on、cache cold/warm，并标记可选 capture/debug 开销。每个支持 profile 的 workload 定义帧目标、分位数、质量阈值和 VRAM 上限；未锁定设备/场景时不写“4.3 ms”“4096 灯”作普遍承诺。

### 10.2 Planner 与 QualityController

Planner 输入 frozen scene/view、device capabilities、当前 residency、目标 profile、最近有效 telemetry、预算、capture 要求和内容支持矩阵；输出不可变 provider/pass DAG、每 view/signal 预算、资源 reservation、fallback/history actions、估算成本和结构化 reason trace。

执行顺序：

1. Capability gating：移除设备不支持或内容不兼容的 provider；不得先选算法再靠 shader failure 降级。
2. Hard resource constraints：满足 attachment/texture/storage/binding/VRAM/queue 限制；预留失败则重规划或拒绝该 view。
3. Quality objective：在误差阈值内选择 provider、分辨率、sample/update 预算和缓存更新量。
4. Stability penalty：切换 provider、清 history、warming 和突然降低质量也有成本；只有预期收益超过切换成本才变更。
5. Execute + observe：实测超预算反馈到下一计划；不得在正在录制的 immutable plan 上偷偷改变参数。

控制器使用有效 GPU timestamp 与 warm-up 后的 rolling P50/P95/P99；异常/被遮挡测量要标记。降档/升档需滞回、冷却时间、确定性 tie-break 和 telemetry replay 测试。具体样本窗口及门限必须由目标 workload 校准，不设跨设备常数。硬内存失败可立即采取 emergency plan，但要可复现且可解释。

### 10.3 优化顺序

先消除错误/浪费，再扩展算法：

1. 修复全量 scene 抽取、重复 light table、per-frame 大对象分配和跨帧身份错误。
2. 建立 per-view work、紧凑 surface 资料与格式/带宽基线；验证材质与 motion 正确。
3. 实测少灯解析与多灯 cluster 的 overlap/溢出成本；按证据决定 stochastic provider 引入点。
4. 对 GI/reflection 做半/动态分辨率、tile classification、可见性早退和增量 cache 更新；每个优化记录误差变化。
5. 最后针对具体 GPU/graph 证据优化 async、pass fusion、压缩/压带宽；不得为了减少 dispatch 破坏责任边界与诊断。

### 10.4 不以任意数值伪装目标

早期文档中的 H1–H4、固定样本/灯数、页预算、4.3 ms 和团队人周只能作为假设草案，不能成为产品承诺。首次 benchmark 前登记硬件、backend、分辨率、场景和图像阈值；实测后才冻结可发布 envelope。若平台差异大，分别发布 profile envelope，不将最高档设备结果外推至集显/主机。

## 11. 作者体验与易用性

### 11.1 两层工作流

- 日常作者入口：创建灯、设置单位/形状/目标、选 `Auto` shadow/profile、查看场景效果与明确警告。
- 高级入口：锁定 provider、采样预算、shadow policy、cache/bake scenario、AOV、seed 与 benchmark manifest。高级选项不能破坏基础语义校验。

预设建议：Indoor、Outdoor、Small Studio、Large World、Stylized；预设是可编辑资产、带来源版本和默认值解释，不是隐藏常量集合。常用入口避免暴露 buffer/page/cluster/reservoir 术语；诊断视图可以展现这些术语。

### 11.2 Import、Bake、Explain

Importer 输出逐对象 conversion report：源单位/坐标、色彩编码、photometric/radiometric 假设、丢失字段、近似映射、unsupported feature 和 provenance。单位/方向不确定时要求选择或拒绝，不做“猜对了”式转换。

每个被拒/降级项的 explain 至少回答：

- 期望能力与实际能力是什么？
- 使用了哪个 provider/profile/quality tier？
- 哪个预算、capability、content 或 residency 门槛导致变更？
- 对画质、噪声、阴影、能量归属、延迟和资源影响是什么？
- 如何定位到 view、pixel/region、light、surface、cache/page 或资产源对象？
- 如何导出同一 plan、seed、资产 hash 和 AOV 的复现包？

Bake UI 显示依赖、增量状态、进度、取消、checkpoint、stale reason、scenario 和原子发布时间。编辑器 Undo/Redo 以命令操作 canonical mutation，不维护独立灯真值。

### 11.3 必备诊断视图

Light influence/overlap、每像素候选与 reservoir sample、单位/发射强度、shadow coverage/page age/dirty reason、surface/cache coverage、GI path ownership、probe residency、reflection miss、raw-vs-denoised、variance、history reject/reset、motion/depth、HDR gamut/clipping、resident/retired VRAM 与 pass timings。每个视图支持导出当前区域与 plan。

易用性退出门不是“API 看起来简洁”：真实新手任务必须完成创建/编辑灯、发现 invalid unit、理解 shadow/GI fallback、复现图像问题和取消 bake；记录操作步数、定位时间、静默错误数与反馈延迟。

## 12. 扩展、ABI 与维护

### 12.1 Provider 合同

Provider manifest 包含 identity/version、ABI range/digest、capabilities、输入/输出信号域、支持 light/closure/content matrix、pass/read-write access、resource budget、history schema、fallback 与诊断字段。注册时验证依赖无环、资源限制、输出归属唯一，以及能力矩阵没有“声明支持但缺准入测试”。

provider 热切换为 `register -> validate -> warm -> frame-boundary atomic select -> drain old submission -> retire`。shader/layout 改变生成新 digest/generation；旧 bindings/pipeline 不跨 generation 复用。第三方 native provider 的 `Result` 错误处理不等于崩溃沙箱；若承诺 host crash 隔离必须采用进程或受限运行时边界。

### 12.2 Schema 与 crate 边界

ABI 以唯一 schema/生成器输出 Rust/WGSL offsets、stride、hash 和 reflection manifest；`repr(C)` 不单独证明 WGSL 对齐正确。Light/Surface/View/Material/Reservoir 分开版本化，布局破坏按 ABI major migration；持久化 asset、bake、capture/replay 有独立 schema 与迁移/拒绝策略。

在实现与 ownership 稳定后，职责可拆分为：`prism_light`/canonical schema、`prism_render_scene` semantic adapters、`prism_render_architecture` contracts/providers/graph、`prism_render_app` view/target/queue/lifecycle、driver backend、authoring/diagnostics tooling。禁止生产依赖回流到 Bevy；旧 lighting adapter 可留在测试/对照 feature 一段期限，但不得参与默认生产 graph。

### 12.3 维护规则

- 一个单位换算权威、一份 canonical light schema、一套 temporal 约定、一种 GPU retirement 协议、一份 workload manifest schema。
- 新 provider PR 必须列出 pass、attachment、buffer、历史、memory live-set、依赖、错误模式、fallback、支持矩阵和 oracle。
- 所有算法参数注明 owner、默认值、约束、单位和版本；不向作者暴露未经设计的内部 magic number。
- 保留生产 registry/API 必须有使用者和删除日期；不保留“以后也许需要”的永久兼容层。
- 不在一个大改中同时改 ABI、surface topology、estimator、temporal history 和 output encoding；依赖上先后分步，每阶段可以独立回滚 provider selection。

## 13. 资源生命周期、multi-view 与 recovery

每份资源记录逻辑 owner、创建 device/layout/target/history generation、最后使用的 submission、requested/reserved/resident/retired-pending/peak bytes。frames-in-flight 由 driver capability 决定；未完成的 uniform arena、texture、page、reservoir、readback staging 不得覆写/释放。

Resize/DRS：新 extent/profile 资源集完整创建与校验后，于 frame boundary 原子发布；旧资源等最后引用完成再退休。零尺寸 surface 暂停 acquire。Capture/offscreen view 有自己的 token/history/内存预算，不能争用窗口 view 的 history。

Device recovery：停止新提交 → 隔离旧 generation → 创建设备与 capability profile → 重建 shader/layout → target/provider resource/bindings → 从 semantic snapshot 派生并上传 → 完整校验后原子发布 → cache/history warm-up。任一步失败不得发布混代资源；GPU history 默认 reset。CPU scene 保留，返回可重试的状态。

常态 resize 不依赖 `wait_idle` 作为回收策略。缓存淘汰、资源扩容或取消 capture 都要服从 completion fence；GPU readback 默认异步并有 lease/取消/过期状态。

## 14. 破坏性实施路线

允许破坏性更新，但持久化 bake、scene、capture/replay 仍必须显式版本迁移或拒绝，不能静默补零。每个阶段同一生产路径只保留一个 owner；旧路径有隔离期限和自动删除门。

| 阶段 | 交付与退出门 | 允许删除的旧假设/路径 |
| --- | --- | --- |
| M0 合同冻结 | canonical fields、units、support matrix、view identity、ABI/schema 生成、workload/evidence 模板 | 禁止继续新增第二灯语义/第二 estimator 约定 |
| M1 真 surface vertical slice | per-view visibility→queue→record→real target；真实材质参数/纹理；depth/normal/base/emission/surface/motion；GPU raster readback 对 CPU oracle；multi-view/resize | identity view、空 bind groups、测试 fixture 作为生产输入、匿名 global queue |
| M2 Direct + shadow + HDR | directional/point/spot 解析 direct；conventional shadow；scene-linear HDR composite/readback；单位/white furnace/遮挡基准 | 无真实 GBuffer 的 direct 样本广播、ambient 偷补、只 compile 作为完成证据 |
| M3 Canonical coverage + many-light | 八类语义逐类适配；area/emissive/environment 候选；cluster/importance crossover benchmark；单位导入 | index-only 公共身份、重复灯 GPU table、静默截断 overflow |
| M4 GI foundation | bake/probe assets、screen path、coverage-aware fallback；path-domain AOV、stale/streaming tests | 混算 GI 的 confidence-only 融合、过期 probe 当真值 |
| M5 Reflection + temporal | roughness/provider policy、raw/variance、每信号 history、motion/reprojection oracle | 全局共享匿名 history、feedback reflection source、错误 motion 兜底 |
| M6 Scale + adaptive | 多灯 stochastic/reservoir provider、虚拟/页化 shadow、quality planner、VRAM/update budget | 无界 cache、全灯逐像素、每帧无解释抖动、常态同步回读 |
| M7 输出与稳定性 | SDR/HDR 协商、multi-target/DRS、device recovery、bake/import/debug UX 和故障注入 | 混代绑定、常态 resize wait-idle、未测 HDR bool |
| M8 量产准入 | 锁定平台/内容 envelope；质量、P50/P95/P99、VRAM、recovery 和 UE/竞品匹配基准（若要对比） | 旧 API/registry/adapter/依赖闭包中不再使用的 production 项 |

实施必须纵向切片，每阶段跑相应真实入口并保存 artifact；未通过退出门不能把后续阶段标 Done。允许旧生产路径在阶段间短期显式 selection，但不能自动混跑产生两套真值。公开资产格式与捕获文件的迁移要另设 schema migration，不以破坏 Rust API 为由丢数据。

### 14.1 当前仓库观察（截至 2026-12-30 检查点）

> 本节写于 2026-10-21，当时的结论是"源码已更新，验证仍待完成"。2026-12-31 按实施状态记录的 §9–§31 重写：多视图 per-view 资源、真实 surface、direct/shadow/GI 主链与 D2 证据都已成立；compact surface profile、SDR/HDR 协商、虚拟阴影仍不成立。

当前可确认的调用链：

```text
PrismCamera / PrismFrustum
  -> per-camera culling -> ExtractedVisibilityViews
  -> fill_queues（admission 仍是三重一致：view/surface 数量、camera Entity、SurfaceView 快照）
  -> SurfaceViewQueues / SurfaceViewTargets（key = camera + output + extent，按 device generation 隔离）
  -> prepare_surface_view_graph_with_view_traces（每 view 各自的 trace；缺 trace 的 view 不跑 GI，也不借别人的）
  -> composite（direct + shadow + GI 上采样 + reflection）-> HDR Rgba16Float
  -> AOV/EXR（仅整帧单 view）或 GPU readback
```

- **多视图已贯通，不再是单 view**：`MAX_TRACED_VIEWS = 4`（`pkg/prism_render_app/src/lighting_trace_gpu/gi_views.rs:107`），超预算记 `SkippedBudget(ViewCount|RayCount)` 而非静默降级；每 view 有自己的 trace slot、target 与 history（`pkg/prism_render_app/src/surface_view_targets.rs:227`）。`RenderQueues::record` 仍不带 view key（`pkg/prism_render_app/src/queue.rs:1243`），所以 per-view 隔离由 `SurfaceViewQueues`/`SurfaceViewTargets` 承担，不是由 queue recorder 承担。
- **surface 仍不是 compact profile**：`pkg/prism_render_app/src/target.rs:40-66` 是 10 张颜色平面（3 张 position + normal / albedo / surface_id / surface_data / material a·b·c），motion 单独走 `TAA_MOTION_FORMAT`（`target.rs:94`）。这与 §6.2「禁止存储高精度 world position 作为默认冗余」相反，是未完成的格式决策，不是实现细节。
- **direct + shadow**：composite 逐像素求值；方向光走级联 + PCSS 变核，区域光走 atlas 追加层 + PCSS + 按形状 tap（状态记录 §14.1、§15、§28、§30）。点光与聚光的阴影仍未接：`pkg/prism_render_app/src/shadow/mod.rs:1` 自述只服务方向光。
- **reflection**：CPU 按 reference 的求和顺序烘焙、GPU 做 split-sum，白炉 0.99975~0.99994（状态记录 §9.2 第 2 条）。
- **GI**：GPU 软件 BVH trace + 按 stable surface id 的 temporal + P2 cell + P3 双边上采样 + 可选三级 à-trous；cell 与 denoise 两条都默认关（`pkg/prism_render_app/src/plugin.rs:172`、`:195`）。
- **输出**：EXR 无压缩、无多 part、无 deep；窗口呈现路径不导出 AOV（`pkg/prism_render_app/src/aov/exr.rs:229`；状态记录 §11.1）。

因此 M 阶段的实际位置是：M1 的退出门（真实 surface、GPU readback、multi-view/resize）在状态记录里都有对应证据（`--lib` 1426/0（1 ignored）、`--tests` 全部二进制 0 failed，见状态记录 §9.1、§12.2，数字口径为 2026-12-30 末次全量）；M2 的 directional 与 area 阴影、HDR 回读有 D2，点/聚光阴影欠着；M3 的八类语义未覆盖（胶囊无阴影槽，盘/线形不进 incident）；M4/M5 有切片；M6 只有 tile 剔除与尚未合并的树，自适应质量未接；M7/M8 未开始。

### 14.2 Direct/GI GPU 主链核对（已构建，按 D 级记账）

> 本节原写"静态检查，未构建"，结论是 `Experimental / Unverified`。2026-12-31 改写：主链已在真 Metal 上提交并回读，下面按"已成立 / 仍不成立"分列。

已成立（有提交、回读与数值断言）：

- WGSL 声明、composite body 与 Rust group/binding 顺序不再是"待构建验证"的未知项：`evaluator_binding_contract_matches_portable_and_bindless_descriptors` 把可移植下限 8 与上限 ≥9 两组绑定期望逐项写出（状态记录 §16.6）。
- direct 已不是 Lambert 原型：composite 走 `composite_principled_pre`（OpenPBR），HDR `Rgba16Float` 回读断言在 `pkg/prism_render_app/tests/native_nonempty_lifecycle_acceptance.rs`。
- GI 命中点直射按 incident 表求值，方向光、点光、矩形区域光三档都有对拍；Metal 与产品 CPU OpenPBR 的最差相对误差 2.38e-7（状态记录 §14.2、§26.4）。
- `gi[surface_id]` 不再"默认当作稠密数组下标"：历史按 `(view lane, stable surface id)` 对齐并校验 `HistoryEpochs`，相机 cut 不作废累积（状态记录 §10.1）。

仍不成立：

- **复杂度仍随像素数 × 灯数增长**：tile 剔除只覆盖有距离窗的 punctual，directional 与 area 不进剔除；light tree 只服务 GI 命中点、不进 composite（状态记录 §12.1、§17.5、§23）。
- **没有 GPU 计时**：`pkg/prism_render_app/src/stats.rs:138-139` 明写不含 GPU 时间戳，`latest_gpu_time_ms` 恒 `None`；"变快了"只能靠 pass/tap 计数间接表示。
- **AOV 阴影仍是逐像素平均标量**，无法回答单灯遮挡（状态记录 §18.4）。
- **证据等级**：主链现在是 D2（提交 + 回读 + oracle），不是 D0；D3/D4（场景序列、平台 envelope、GPU 分位数）没有。

Direct 的退出门因此缩小为四项：点/聚光阴影、区域光解析立体角与击点 shadow ray、AOV 逐灯可见度、EXR 压缩与多 part。四项都在状态记录 §32.1 里带行号列出。文件存在、shader 字符串或 compute dispatch 依旧不算证据。

## 15. 质量、性能和生产准入

### 15.1 证据等级

| 级别 | 含义 | 不可替代 |
| --- | --- | --- |
| D0 | 设计与源码路径已定位 | 编译、执行和正确性 |
| D1 | 单测/ABI/CPU oracle/构建测试通过，命令与版本可重现 | 真实 GPU surface/lighting 像素 |
| D2 | 原生 GPU 路径提交、回读并通过数值 oracle | 完整场景观感、长时间稳定和性能 envelope |
| D3 | 场景序列、时域、平台/内容边界、恢复/压力及资源 tests 通过 | 目标量产负载成本 |
| D4 | 锁定设备和 workload 的质量/时间/显存/稳定性/工具链全部达标 | 未测设备、内容或 profile 上的普遍保证 |

### 15.2 必须建立的验证族

| 验证族 | 核心 fixture / artifact | 通过含义 |
| --- | --- | --- |
| Contract/identity | create-edit-remove-recreate、跨 scene/epoch、delta replay | 无 stale handle、更新丢失或跨 scene 误映射 |
| Surface/View | 多相机不同 target/layer、透视/正交、jitter、resize、camera cut | 真实 per-view GBuffer 对照，matrix/work/target 不串线 |
| Material | metallic/roughness/normal/AO/emissive/alpha 小型金样 | 逐像素读回响应真实纹理，raster/reference closure 一致 |
| Direct/units | analytic light、距离/角度/IES、white furnace、dark room | 与 CPU reference 在预设数值容差内，单位/能量可解释 |
| Shadow | thin wall、自遮挡、contact、cascade/page 边缘、移动 caster | 无 stale page/接缝/错误 bias，budget fallback 可诊断 |
| GI/reflection | Cornell、屏幕外灯、镜面阶梯、probe miss/stale、动态物体 | path AOV 证明无重复，空间/时间误差通过 manifest |
| Temporal/output | moving object、skin、cut、DRS、曝光 ramp、SDR/HDR switch | motion 与 exposure oracle 正确，history reset 和 EOTF 有效 |
| Scale/resources | 64/256/1024/4096 lights + overlap sweep；page/cache pressure | 报 P50/P95/P99、误差、VRAM、overflow、recovery，不能只报均值 |
| Lifecycle/failure | resize、buffer growth、device loss、submit/readback failure、cancel bake | 无混代/在途覆写/资源泄漏，失败状态可复现 |
| Product usability | 新手任务、导入、explain、烘焙取消与定位问题 | 有定位时间/操作数/静默误差记录及可重放包 |

### 15.3 性能 workload manifest

每个性能/质量结果至少保存：source commit 与 dirty diff digest、toolchain/features、shader/ABI digest、GPU/CPU/driver/backend/OS/power、scene/asset/camera path hash、内部/输出分辨率、profile 与 plan digest、warm-up 与采样帧、timestamp 来源、重复次数、图像/reference 规则、P50/P95/P99 GPU critical path 与整帧、峰值 VRAM、分 pass 原始数据、history/cache 状态和 AOV artifact。阈值测试前登记，测试后不得为通过而改门槛。

UE/Unity/其他竞品对比需锁定同硬件、同场景/资产/相机、输出尺寸、质量主观等价标准、功率/温度和测量方法；报告画质差异、P50/P95/P99、显存和输入延迟。没有匹配实验时只能称设计参考，不能宣称超越。

## 16. 冻结决策与需实测项

| 决策 | 本版结论 | 重新评审必须带来 |
| --- | --- | --- |
| Light authority | `LightScene` 唯一权威 | 可证明语义断层无法由 adapter 解决的具体用例与迁移 |
| 主路径 | 真 per-view opaque surface 后 evaluate lighting | 支持目标必须绕过 GBuffer 的 workload + matched benchmark |
| GI mixing | 默认互斥 fallback；复合 estimator 要数学合同 | proposal/PDF/measure/偏差实测与 reference |
| Hardware RT | 可选 provider，不做 core 依赖 | 明确目标设备、质量收益、授权与 fallback 方案 |
| Profile | workload/capability/budget 驱动 | 固定平台 envelope 的质量/成本数据 |
| Surface format | 先验证现有约束与 compact 候选，实测锁定 | format feature、带宽、误差、attachment limit 的跨设备数据 |
| Async | 可用则由 graph 管理，不预先许诺收益 | 正确 A/B critical-path 时间与同步成本 |
| 性能指标 | P50/P95/P99、错误、资源、质量同时报告 | 完整 D4 manifest，不接受单帧/平均值 |

重点待测：GBuffer 精度与写带宽、独立 motion pass 成本、software BVH 更新与 alpha/skinning 支持、area light crossover、shadow page 粒度/失效频率、probe 编码/spacing、temporal reset 对观感的影响、不同 GPU 上质量控制滞回和异步 overlap。

## 附录 A. 一手产品/技术参考与采用限制

以下为本次设计查阅的官方入口（核对日期：2026-10-21；Epic 页面当前标注 Unreal Engine 5.8），页面可能随产品版本变化；在具体 provider 准入时仍须锁定版本/commit、许可证和实验记录。

1. [Epic — Lumen Technical Details](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine)：multiple tracing methods、screen trace 后备路径、surface cache 覆盖和可视化。
2. [Epic — Virtual Shadow Maps](https://dev.epicgames.com/documentation/en-us/unreal-engine/virtual-shadow-maps-in-unreal-engine)：按 receiver demand 分配 page、跨帧缓存/失效，以及平台/几何适配边界。
3. [Epic — MegaLights](https://dev.epicgames.com/documentation/en-us/unreal-engine/megalights-in-unreal-engine)：importance sampling、固定样本成本与随 per-pixel lighting complexity 增长的质量/denoise 风险。
4. [NVIDIA RTXDI — Integration Guide](https://github.com/NVIDIA-RTX/RTXDI/blob/main/Doc/Integration.md)：算法深度依赖应用的材质模型、场景表示、ray tracing、GBuffer 和图形 API；renderer 要提供 bridge。
5. [Unity Graphics — Adaptive Probe Volumes](https://github.com/Unity-Technologies/Graphics/blob/master/Packages/com.unity.render-pipelines.high-definition/Documentation~/probevolumes.md)：自动化 probe placement、per-pixel use、baking sets/scenarios/debug 文档入口。
6. [Unity Graphics — APV Streaming](https://github.com/Unity-Technologies/Graphics/blob/master/Packages/com.unity.render-pipelines.high-definition/Documentation~/probevolumes-streaming.md)：磁盘/CPU 到 CPU/GPU 的分层驻留与大型世界按 cell 流式。
7. [Epic — Physical Lighting Units](https://dev.epicgames.com/documentation/en-us/unreal-engine/using-physical-lighting-units-in-unreal-engine)：用 lux、candela、lumen、nits 等明确单位改善 authoring；Prism 仍需定义自身的光谱/色度与辐射度转换假设。

以上仅支持“参考机制”和设计取舍，不支持“Prism 已具备等价能力”或性能结论。

## 附录 B. 提交评审最小检查单

每个 lighting 修改回答：

- 它改变哪份 canonical data、哪个 revision，是否会影响保存资产/ABI？
- 它估计/生成哪个辐射域，单位、颜色空间、曝光域和 validity 是什么？
- 它消费哪个 view/target/surface/provider generation，current↔previous identity 如何对应？
- 新增多少 pass、draw/dispatch、attachment、bandwidth、VRAM live set、history/cache/page 与 CPU 成本？
- 如何处理 unsupported input、budget overflow、stale resource、resize、device loss、submit failure？
- fallback 如何选择，是否重复能量、产生偏差或改动时间稳定性？作者在哪里看到原因？
- 有哪些 CPU oracle、真实 GPU readback、AOV/golden、时域和性能 evidence？对应退出门是什么？
- 是否已能删除旧 API/兼容 adapter/重复 cache？如果不能，负责人和删除阶段是什么？

缺少答案时，能力维持 `Planned/Experimental`，不进入默认 production profile。
