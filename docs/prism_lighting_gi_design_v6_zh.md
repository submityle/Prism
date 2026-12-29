# Prism 原生 Light / Shadow / GI 统一设计基线 v6.0

> 状态：**目标架构与迁移基线**，不是功能完成声明。文档把 Light、阴影、GI、反射纳入同一套原生渲染所有权；每个能力均区分「已验证实现」「当前未闭环」「目标设计」。目标性能数值须经硬件与场景基准校准，不作为承诺。
>
> 关系：本文件整合附件中的《Prism 次时代光照 / GI 设计 v3.1》、仓库既有 `prism_lighting_gi_architecture_zh.md` v2.6 与 `prism_lighting_gi_design_v5_implementation_zh.md`。v2.6 继续作为 recipe / 预算 / 质量度量的架构参考；v5 保留已实现代码路径与迁移证据；本文件作为 Light 域统一实施基线。出现冲突时，以源代码、测试和最新实施证据决定“当前状态”，以本文件的所有权与契约规则决定“后续目标”。

## 1. 决策摘要

Prism 不再把“Light 系统”理解为一组 ECS 光源组件，也不再以 GI 算法集合代替完整照明产品。目标是形成一条统一、可解释、可降级、可测量的照明流水线：

```text
作者数据 / 导入器
  → Canonical LightScene + SceneDelta
  → GPU Light Tables / Geometry-Radiance Scene
  → View Work (cluster / tile / stochastic candidates)
  → Direct + Shadow + Diffuse GI + Specular
  → temporal / spatial reconstruction
  → composition / exposure / display transform
  → present 或离线输出
```

核心决策：

1. **域所有权先于算法选择。** `prism_render_architecture` 定义 renderer-agnostic 契约与 CPU oracle；`prism_render_app` 负责抽取、资源生命周期和 RenderGraph/RHI 接线；`prism_render_scene` 提供材质、几何、可见性和着色权威。禁止新建第二套 LightScene、第二套材质模型或旁路提交路径。
2. **一份语义，多种执行 recipe。** Exact clustered、随机直接光/ReSTIR DI、VSM、probe GI、screen-space、software/hardware trace 是可组合的实现策略，不是互相独立的用户 API。唯一规划入口必须能解释选中、拒绝、降级及资源成本。
3. **先建立可工作的保底路径，再逐步增加质量。** 无硬件 RT、无 bindless、无 async compute 的设备仍能得到确定性直接光与明确退化结果；高级能力通过 capability gate，而不是让核心路径依赖特定 GPU 功能。
4. **预算决定准入，实测决定默认值。** 不把“4096 灯斜率 ≤25%”“H2 4.3 ms”“每帧 34 页”等附件数字当成已证明门槛。所有目标须标记硬件、分辨率、场景、灯分布、shader/profile 与 P50/P95/P99；无样本数据时为候选预算。
5. **增量与稳定身份是默认路径。** Light 编辑不应每帧全量重建/上传；handle generation、revision/epoch、GPU completion fence 和设备代际共同定义有效性。
6. **破坏性迁移是允许的，但要有一次性切换边界。** 旧入口由明确的迁移提交删除；不长期保留双向同步、隐式转换或兼容适配层。

## 2. 目标与边界

### 2.1 产品目标

- 支持可扩展的方向光、点光、聚光、矩形面光、圆盘光、胶囊/线光、天空/环境光及 emissive emitter；未实现形状不得伪装成已支持。
- 直接光、阴影、漫反射 GI、间接镜面与环境项共享 canonical scene identity、预算诊断和质量策略，但保留各自正确的信号/历史/失效语义。
- 覆盖静态、混合、动态内容；性能不足时能保持可解释的画面输出，而非无声跳过 pass 或使用不一致的光照近似。
- 提供从场景导入、单位校验、作者配置、调试视图、性能解释到回放捕获的完整工作流。
- 在多 GPU API / feature level 上提供一致的语义和可声明的质量差异；不宣称所有设备画质与性能等价。

### 2.2 本基线不承诺

- AAA 级画质、实时多 bounce GI、完整材质/纹理命中点求值或生产性能已达成。
- 所有 8 类灯在所有阴影算法与所有硬件上完全同质。
- 移动端、离线 path tracer、体积介质专用照明、毛发/水专用着色、虚拟几何系统一次性纳入首个垂直切片。
- 未经匹配硬件和内容比较的“超过 UE / Lumen / MegaLights”结论。

## 3. 参考产品带来的工程结论

- Unreal MegaLights 说明随机重要性采样可以把大量动态灯的直接光成本从“逐灯全屏评估”转向固定样本预算；代价是复杂灯分布会降低估计质量，并把负担转移到 guiding、去噪和 ray scene 表示。它也明确指出 VSM 与 ray-traced shadow 的每灯准备成本和场景表示质量并不相同。[1]
- Unreal Lumen 的屏幕追踪优先、再退回更可靠场景表示，说明 screen-space 应是细节补充而非唯一 GI/反射真相；GI 与反射可以共用部分场景查询，但仍需分开质量、历史与材质语义。[2]
- NVIDIA RTXDI 把 reservoir/resampling 算法与 renderer 自有的材质、场景表示、ray tracing、G-buffer、图形 API bridge 分开；这支持 Prism 只抽象稳定契约，不应把应用所需的 renderer 事实藏进一个“万能 GI crate”。[3]
- Unreal 的 mobility 与多 shadow method、Unity Adaptive Probe Volumes 的分层烘焙/体积工作流共同说明：作者体验不仅是“灯组件”，还包括静态性、烘焙/动态融合、调试和生产流程。Prism 可借鉴工作流，但不照搬产品内部数据结构。[4]

以上是产品架构参考，不表示 Prism 已实现这些能力，也不证明某算法在 Prism 的目标硬件上更快。

## 4. 架构与 crate 所有权

### 4.1 单向数据流

```text
Authoring / Import
  LightComponent, Environment, ProbeVolume, QualityContract
       │ validate + normalize
       ▼
Canonical Scene (main-world authority)
  stable handle + generation + field revisions + journal sequence
       │ Extract / immutable snapshot
       ▼
Render LightScene (render-world snapshot)
  directional / punctual / area / environment tables
  geometry instance + material execution identity + emitter mapping
       │ Build / Plan
       ▼
GPU resident tables + view work + pass/resource plan + Explain report
       │ Execute
       ▼
direct → shadow visibility → diffuse GI → specular → reconstruction
       │ Resolve
       ▼
composition → exposure → display transform → target
```

Build 阶段产物必须携带 lineage/sequence/epoch/revision。执行阶段只消费同一冻结快照；任何跨帧或异步结果都验证 generation、epoch、device generation 和 query identity。输出只在对应 GPU submission 成功后确认写入状态；失败、取消或设备丢失不得推进缓存确认点。

### 4.2 所有权边界

| 域 | 权威位置 | 负责 | 不负责 |
|---|---|---|---|
| Light 语义与稳定 identity | `prism_render_architecture::lighting` + canonical scene owner | light 类型、单位、有效性、handle generation、delta、预算语义、CPU oracle | GPU buffer / RHI / ECS 专用组件 |
| 提取与 GPU 生命周期 | `prism_render_app` | Extract snapshot、缓存、table reconcile、buffer upload、submission fence、device recovery | 另一套可编辑 LightScene、材质规则 |
| 材质/几何/命中点权威 | `prism_render_scene` 与既有 scene/material contracts | primitive identity、材质执行、几何版本、surface reconstruction | Light 的作者 API 与 budget policy |
| recipe / plan / diagnostics | `prism_render_architecture::lighting` | recipe 白名单、capability/quality/budget gate、EXPLAIN、统计契约 | 调用 GPU 设备 API |
| 帧图执行 | `prism_render_app` + scene passes | 声明读写、依赖、资源版本、提交、输出 | 各模块自行创建绕过 frame graph 的 queue submit |
| 编辑器与 tooling | editor/app tooling | 作者检查器、DebugView、capture/replay、导入诊断 | 复制 runtime 状态为第二权威 |

不为“未来看起来更整洁”拆出多组新 crate。只有当稳定边界、依赖方向、独立测试与消费方已被证明后才抽 crate；首期在现有 crate 内按模块维护。

## 5. Light IR、物理语义与作者 API

### 5.1 类型与正交属性

Light 形状：`Directional`、`Point`、`Spot`、`Rect`、`Disk`、`Capsule/Line`、`Sky/Environment`。Emissive surface 属于 `Emitter`/材质辐射场景，不冒充普通 ECS light；在采样与能量账本中可与 area-light proposal 统一。

各形状共享 `LightCommon`：稳定 identity、可见性/通道、色彩、mobility、影响范围、贡献策略、阴影策略与 revision；形状数据存于专属 payload/table。不得用一个稀疏大 struct 填满所有 shape 字段。GPU ABI 由单一 Rust 定义/代码生成或显式 parity test 管理，验证 size/alignment/offset/stride/endianness/neutral value；禁止手工在 Rust/WESL 各维护一份“看起来相同”的布局。

正交维度：

- **单位**：方向光用 illuminance（lux）；点/聚光的作者输入明确区分 luminous intensity（candela）与总 luminous flux（lumen）；面光明确 radiance/luminance 与尺寸之间的关系；内部统一到 renderer 的线性物理语义。曝光 EV 只作用于 view/composition，不混进 light intensity。
- **色彩**：线性工作色域中的 RGB + 可选色温/光谱近似；色温与手工 RGB 同时设置时给出结构化冲突策略，不静默叠加。
- **修饰**：IES、light function、barn door、源尺寸/角半径、cookie 等以可选 feature/资源绑定表达；缺失资源有明确 fallback 与诊断。
- **Mobility**：`Static`、`Stationary`、`Dynamic` 表示允许的缓存/烘焙策略，不是不同 light 类别。移动一个 Static light 时必须触发重烘焙/转动态或拒绝操作，不能靠陈旧缓存继续显示。
- **Contribution policy**：direct、diffuse indirect、specular、volumetric、shadow、light-linking/channel 等可单独控制并进入 plan；避免靠特殊材质或隐藏全局开关改变物理能量。

### 5.2 公共易用层

示意 API（目标形态，非当前 API/编译保证）：

```rust
let key = lighting.add(Light::spot()
    .candela(1_500.0)
    .outer_angle_degrees(25.0)
    .color_temperature_kelvin(4_000.0)
    .shadow(ShadowRequest::Quality(ShadowQuality::High)));

let report = lighting.explain_view(&camera, &scene_snapshot);
```

作者 API 应提供 builder + 序列化 schema + 导入映射 + 编辑器检查器；同一语义不能因使用 Rust、scene file 或 UI 而产生不同默认值。单位必须可见，角度单位写入方法名或新类型；构造时检查 finite/range/shape-specific constraints，错误携带 light identity 与字段名。提供 `Auto` profile，但始终可导出最终 plan、覆盖选项和每项降级原因。

glTF `KHR_lights_punctual`、USD 常用 light schemas、其他引擎交换格式作为 adapter；坐标系/单位/强度转换各有测试，不承诺从任意源格式无损往返。导入器只产 canonical authoring data，不直写 GPU buffer。

## 6. 稳定句柄、增量更新与资源生命周期

### 6.1 Identity

CPU identity 至少包括 `(scene lineage, slot/index, generation)`；缓存 key 另含规范化内容 revision 和 relevant epoch。场景替换即使 sequence 数相同，也必须通过 lineage/identity 识别。generation 防止删除后复用槽位造成 ABA；不同 scene/table 的 handle 不可互换。

### 6.2 GPU table

- 按类型或 ABI-compatible payload 使用稳定槽位表；shader 可读 `capacity`，槽位空洞写安全 neutral payload，不能把 `live_len` 当索引上限。
- 修改产生合并 dirty ranges；低脏比例上传区间，高脏比例升级整表上传。阈值是 profile 参数，基准测试校准。
- 删除先写 neutral payload 并提交；只有 neutral 写入所在 queue fence 完成后，该 slot 才能以新 generation 回收。
- `UploadPlan` 是不可变快照；plan 后发生的新修改不能被旧 submission 的 acknowledge 一并清除。
- table buffer 扩容或 stable hole 导致容量越界时，走显式低频 compaction：等待相关 queue idle/fence，重映射 handle、清空旧 temporal/cache identity 并重建 GPU table。compaction 不可在帧内隐式发生。
- device lost/recreate 递增 device epoch；GPU resident state 失效，CPU canonical snapshot 仍是重建来源。

禁止未经性能与生命周期证明的“表永不删除”墓碑方案；也禁止每帧 dense rebuild 作为默认实现。容量上限、generation/fence 回绕与资源上限均需有可测的失败路径。

### 6.3 上传与提交事务

`prepare -> stage/write -> submit -> acknowledge(plan, exact_fence)` 是事务。没有成功 submission，就不确认该 plan；completed fence 用于 slot 回收，不以 CPU 帧编号代替 GPU 完成值。多 queue 时按资源所有 queue 的依赖/完成语义回收。上传字节数、范围数、完整 rebuild 次数均进入 telemetry。

## 7. 直接光与工作生成

### 7.1 两条互补执行路径

1. **Exact path**：小/中等局部灯量下，用可见性驱动的 cluster/tile/light list，逐灯 evaluate BRDF；有明确 overflow handling（分批、fallback 或有损采样，并在 Explain 标出），绝不静默丢灯。
2. **Stochastic path**：高灯密度场景中，对 tile/surface 选重要灯 proposal，再以 RIS/ReSTIR DI 重采样；固定样本预算控制成本，variance/偏差由 temporal/spatial reconstruction 处理。目标分布、proposal PDF、visibility、Jacobian、weight normalization 必须在 CPU oracle 与 shader 一致。

由 planner 按 capability、可见灯密度、材质成本、shadow mode、历史有效性和预算选择 path。质量档不能只用“总灯数”切换；一盏全屏大面积灯和数百盏局部灯的负载不同。

### 7.2 Light hierarchy 与采样

支持 emitter / area source 时使用层次分布或 light tree，输入包含保守的空间 bounds、功率/材质/方向项；每像素/cluster 选择在可预期成本内。初版可有界线性/分层扫描作为正确性 baseline，后续结构由 workload benchmarks 选择。Delta light 与 area light 的测度不同，不可把 delta 直接塞进连续 solid-angle PDF。所有 estimator 明确其 target integral 与支持集。

## 8. 阴影系统

### 8.1 Provider 不与 Light 类型绑定

`ShadowRequest` 描述是否需要、质量/软硬、更新频率和容许成本；planner 选择 provider：传统 shadow map、virtual page shadow map、ray-traced visibility、screen/contact refinement、baked/static cache。provider 报 capabilities、cost estimate、cache identity 和 fallback，不修改 light 的物理定义。

### 8.2 分阶段支持

- Baseline：方向光级联/clipmap 及点/聚光常规 shadow map 先闭环；正确性和阴影缓存失效有 CPU/GPU tests。
- Scalable：稀疏虚拟 shadow page pool；按 view demand 请求页面，page identity 含 light generation、view/projection、caster revision、page coordinate；显式 budget、pinning、eviction 和 miss fallback。
- High quality：area-light soft shadows 可由多样本 ray visibility 或经测量的 VSM/filtering 近似。不要声称 VSM 对任意面光具有真实面积光可见性；阴影语义、近似误差、每灯准备成本单独说明。
- Contact/screen-space shadow 只补屏幕可见的局部细节，必须在离屏和 disocclusion 处退回 scene provider。

页预算是每个 view/frame 的准入预算，不硬编码每种 light 固定页数作为普适最优值。页用尽按影响/屏幕覆盖/历史稳定性分配，降级可视化并进入 Explain/telemetry。

## 9. GI、材质辐射与反射

### 9.1 RadianceQuery 权威边界

GI/ray trace 命中后必须通过 scene/material 权威查询获取 emission/BSDF/法线/UV/纹理等所需信息。primitive stable ID、instance generation、geometry/material revision、epoch 必须可映射；BVH reorder 后仍保持 radiance 对齐。外部 triangle-indexed radiance 可用于 oracle 与测试，但不能被描述为 production material evaluation。

首个材质求值切片应由明确支持列表组成（例如不透明、无纹理、Builtin Unlit），未支持的 Lit/纹理/动态通道材质显式 reject 或走可解释 fallback；不得用默认颜色蒙混过关。扩展顺序先补 surface reconstruction/纹理采样，再扩 shader/material domains。

### 9.2 漫反射 GI

按信号质量组合：

- `Probe/volume GI`：低成本、稳定的低频环境/间接光底图；volume/brick 稀疏驻留，含可见性/漏光控制、烘焙与动态更新 policy。
- `Screen-space trace/probe`：补当前视图细节，只对屏幕可见数据负责；屏幕边缘/遮挡/离屏明确 fallback。
- `World-space trace`：由 scene representation 提供较可靠的离屏几何查询；软件 BVH/SDF 与硬件 RT 是 backend，不是语义 API。
- `ReSTIR GI/cache`：仅当 hit radiance、PDF、重投影身份、reuse bias 与失效契约闭合后进入生产 planner。算法模块/CPU oracle 已存在不等于已接到宿主 GPU frame graph。

每类信号都声明 target, pdf/support, bias bound, raw variance, history domain 和 invalidation. 多信号混合前先证明 estimator 目标兼容；`sum(weights)=1` 只说明凸组合，不能单独证明能量守恒或无偏。对于不兼容的估计器，采用明确定义的分层合成/优先级，而不是任意按方差归一混合。

### 9.3 反射

粗糙度/材质域决定 SSR、probe split-sum、world trace 或 planar reflection 的组合。SSR 只覆盖 screen-space 命中；离屏/历史拒绝回退到 probe/environment 或 world trace。半分辨率上采样、roughness transition、energy compensation、透明层分别验收。漫反射 GI 与镜面反射可共享 RadianceQuery 和 scene cache，但必须拥有独立 history、denoiser 参数、误差指标和 recipe 白名单。

### 9.4 Temporal 与 denoise

历史信号最少携带 surface identity/normal/depth/motion/material revision、light/environment epoch、view rect、render scale、sample pattern id。遇到 camera cut、表面不连续、材质/灯影响域变更、device/profile 变化时按影响范围 soft/hard invalidate；禁止全局 reset 作为唯一策略，也禁止 stale history 悄悄参与。

按 direct diffuse/specular、GI、shadow、volume 等信号分离 history 和 denoise policy。分别测 raw variance、temporal accumulated error、post-denoise MSE/FLIP/ghosting/blur；不能以 variance 下降替代图像保真度通过。

## 10. Quality、Budget 与 Explain

### 10.1 质量不是单一档位常量

合成 `QualityContract` 由 project defaults、device profile、view/camera、scene overrides、per-light requests 叠加；冲突需稳定优先级和诊断。设备能力决定可选 provider；质量目标和动态预算决定计划；运行期测量只做限幅调整，不偷偷改变作者语义。

规划输入至少包括：view extent/scale、visible light candidates 与 overlap、surface/material cost class、shadow request、ray-scene coverage、历史有效比例、当前 GPU/CPU budget、memory residency、queue capability、determinism requirement。

预算分成可回收分区：direct、shadow、GI、specular、reconstruction、streaming/cache，并保留 reserve。调度器先选计划，再依据有效测量反馈在安全边界内调质量；成本模型未经数据校准的字段标记为 estimate。

### 10.2 可解释失败

每个 pass/recipe/provider 产生 `PlanDecision`：`Selected | Rejected(reason) | Degraded(from,to,reason) | Deferred(until)`，附 capabilities、budget delta、expected/observed cost、resource residency、影响 signal。EXPLAIN 对整 view 和 pixel/cluster 查询保持同一语义来源。DebugView 按契约自动注册；至少提供 light contribution、cluster overflow、shadow pages/misses、GI source/history validity、variance/error、fallback reason 和 memory residency。

## 11. 性能、画质、易扩展、易维护的工程门槛

### 11.1 性能

- Light scene 提取与 GPU 上传按变化量衡量；报告 CPU extract/build、上传 bytes/ranges、allocation/rebuild、GPU pass、sync/wait、memory peak。
- 以灯数、可见灯数、每像素 overlap、shadowed-light 比、area-light/材质复杂度作为自变量；至少跑 scaling series，不用单一“4096 lights”数字代表全部负载。
- 报告 CPU 与 GPU P50/P95/P99；GPU 数据用 timestamp query，分离 graph scheduling、queue overlap 和真正 GPU execution；标出动态分辨率/内部像素数。
- 固定机型、驱动/API、scene hash、shader/profile、camera path、warm-up、温度/功耗条件；结果带置信度和原始 capture。
- 所有预算采用吞吐/质量双指标：固定样本数下记录误差与时间，固定误差阈值下记录样本/时间。

### 11.2 画质与正确性

- 解析测试：单位、衰减、spot cone、面光 PDF、delta/continuous measure、BRDF × cosine、MIS/RIS normalization。
- GPU parity：CPU oracle 与 GPU intermediate 对拍，明确容差、精度模式和确定性要求。
- 图像门槛：reference image、linear HDR radiance error、PSNR/SSIM/FLIP、能量/flux、ghosting/blur、接缝、漏光分别统计；图像得分不能覆盖物理错误。
- 场景矩阵：静态室内、室外方向光、大量局部灯、多个重叠软阴影、动态遮挡、离屏 GI、镜面粗糙度阶梯、材质/纹理变化、streaming/cell unload、camera cut/device recovery。
- 降级单调性只在共享 target、相同曝光/显示变换和明确定义的误差度量下验收；“能量不得增加”不能作为所有近似/艺术向模式的普适规则。

### 11.3 扩展与维护

新增 light shape 必须走清单：author schema/import → canonical validation → payload ABI/neutral value → CPU sample/eval/PDF oracle → GPU implementation → shadow/provider compatibility → budget/cost → DebugMeta/Explain → migration/schema version → tests/benchmarks。

新增 recipe 必须明确 reads/writes/resource lifetime、target estimator、capabilities、failure fallback、history/invalidation、deterministic seed、budget model 与 test oracle。只新增算法而未接入 plan/RenderGraph/telemetry 不算 runtime 功能。

CI 静态门禁：crate dependency direction、无 framework legacy lighting dependency、ABI parity/hash、WESL validation、schema migration、recipe whitelist coverage、shader variant budget、禁未使用旁路 submit、禁止无诊断 fallback。模块抽取应由真实复用/依赖需求驱动，不以预定 crate 数为完成目标。

## 12. 迁移与里程碑

各阶段均须在进入下一阶段前保留正确性、GPU parity 与可回退的 source-control checkpoint。旧 API 可在对应阶段一次性破坏性删除；不可让新旧两条运行时路径长期并存。

| 阶段 | 交付纵切 | 完成条件 |
|---|---|---|
| M0 语义与身份冻结 | canonical light IR、单位/颜色/验证、handle generation、journal/revision、ABI parity | CPU oracle 与 schema tests 通过；所有字段有 owner；明确迁移删除表 |
| M1 作者到 GPU 表 | 组件/import → canonical scene → extract → stable slot GPU tables → fence ack/reclaim/device replay | create/update/remove/slot reuse/scene replacement/device loss 覆盖；只上传变化区间；帧图无旁路提交 |
| M2 直接光闭环 | directional/point/spot exact clustered path，明确 overflow 与 Explain | 多灯、不同 view、material BRDF 对拍；性能 scaling 数据可复现 |
| M3 阴影闭环 | 方向光与一种局部光 provider，静态缓存和动态更新策略 | caster/light/view revision 正确失效；budget exhaustion 有 fallback；GPU image tests |
| M4 随机直接光 | area emitter/light tree proposal + RIS/ReSTIR DI + denoise | target/PDF/visibility 数学 oracle、temporal/spatial bias、与 exact reference 图像对比 |
| M5 RadianceQuery 纵切 | scene geometry hit → surface reconstruction → material response → emission | 支持域明确；material/texture revision 同步；unsupported 域无静默假结果 |
| M6 GI 与反射 | probe + screen-space + world trace fallback；漫反射与镜面分路 | 一帧图完整接线；离屏/历史失效路径；CPU/GPU/图像 oracle；memory/budget 受限 |
| M7 产品化 | author UI、import diagnostics、EXPLAIN、DebugView、capture/replay、H×S 性能报告 | 新用户可定位“为何灯不亮/阴影缺失/GI 被拒绝”；发布门槛可复现 |

阶段可以按验证结果重排；禁止仅凭计划表宣称项目工期或 AAA parity。若性能 spike 证伪某 backend，应替换 provider，不推翻语义/API 契约。

## 13. 现有仓库状态快照（2026-10-20）

以下是本次文档生成时可见的源码/文档边界；并行改动可能尚未完成、验证或提交，必须在合并前重新检查。

- `prism_render_architecture::lighting` 已有 recipe、plan、budget、trace、cache、replay、shadow、GI reservoir 等契约/CPU reference 资产；存在这些模块不等价于完整 GPU 产品路径。
- `prism_render_app` 已有原生 light extraction、directional/point/spot ABI upload、direct-light 与初始 GI compute/trace candidate 路径，以及提交/呈现相关接线；现状和具体 parity 以 v5 实施记录与对应测试为准。
- 当前工作区已把 `IncrementalGpuTable` 接到 canonical directional/punctual handle、GPU byte-range 写入和帧提交确认；window/offscreen 使用成功 submission fence，bundle replay 会触发新 GPU copy 全量 rebuild。device/queue epoch 的 CPU 生命周期用例已补，但本轮尚未跑完测试或物理 GPU 验证，故仍是“代码已接线、验证未完成”。
- 受限无纹理 Builtin Unlit 的材质权威辐射求值已有首片记录；它不是通用材质/纹理命中点重建，也不是完整场景 producer。
- VSM/虚拟页驻留、全灯型真实阴影、完整多材质 GI、生产级 ReSTIR DI、world-space 多 bounce、完整 SSR/probe 反射、完整 scene→present parity 与性能 H×S 实测，仍应根据当前实现清单逐项核验；不得因架构文档存在而记为 done。

本快照是文档生成时点，不替代逐 commit 的测试记录，也不代表当前工作区后来已验证。

## 14. 首批验收矩阵

每条测试记录 `hardware class × API × driver × resolution × scene hash × profile × seed × percentile`。H1/H2/H3/H4 是能力类别而非具体产品型号；先选实际目标设备，再冻结名称和阈值。

| 场景 | 核心变量 | 必须通过的断言 |
|---|---|---|
| S1 室内小灯 | point/spot overlap、动态遮挡 | 单位/衰减 oracle；阴影缓存正确失效 |
| S2 日照室外 | directional + sky/environment | 方向光级联稳定；天空/探针不重复注能 |
| S3 高灯密度 | 8→N lights、cluster overlap、不同影响半径 | exact/stochastic 切换有诊断；画质与时间 scaling 报告 |
| S4 面光软影 | Rect/Disk、源尺寸、接触边缘 | PDF/area normalization；软影 bias/noise 和 GPU 成本 |
| S5 动态角色/材质 | skin/deform/material revision | hit/material identity 正确；历史拒绝不重影 |
| S6 离屏 GI | 屏幕边界、遮挡、probe fallback | SSR/screen trace 不作为离屏真值；无黑洞/漏光回退 |
| S7 镜面阶梯 | smooth→rough、反射离屏 | provider transition 无接缝；history/denoise 分离 |
| S8 流送/设备恢复 | cell unload/load、device epoch | handle 不 ABA；GPU table/cache 能安全 replay |
| S9 回归/确定性 | 固定 seed、capture/replay | 计划和结果可复现；误差在声明容差内 |

通过规则：correctness gate 失败即不进入性能判定；性能目标与图像误差必须同时通过；N/A 要写明原因和目标范围，不能等同 pass；不允许自动跳过所有物理 GPU 检查后仍报全绿。

## 15. 风险与明确拒绝的设计

| 风险/反模式 | 处理 |
|---|---|
| 固定“4096 lights / 4.3 ms”被当成承诺 | 先建立匹配 workload 基准；以测量结果设 profile 门槛 |
| 一个 pass/recipe struct 同时管图、budget、async、缓存、UI | 分开 graph declaration、execution policy、cache effect、debug metadata，由 planner 编译校验 |
| 每灯固定页数、每 pixel 固定 recipe | 按可见影响、误差目标与 frame budget 动态分配，并输出原因 |
| screen-space GI/SSR 被描述为完整世界光照 | 明确其 coverage，必须有 probe/world fallback |
| 用 ∑w=1 宣称能量守恒，或按 `1/variance` 直接混不同 estimator | 先定义 target/PDF/support/偏差；不相容 estimator 不做无证明混合 |
| 将自发光三角简单当 point light | 保留面积、方向/法线、radiance 与采样 PDF；用 emitter proposal |
| 固定 6 个 crate / 固定工期作为架构成功标准 | 以所有权、依赖方向、可独立测试和闭环交付为标准 |
| 测试只跑 null backend 或 shader 编译 | 分层要求 CPU oracle、真实 GPU dispatch/readback、宿主帧图和图像/性能验收 |
| 内部直接改 shader 常量做自动调档 | 所有调档经质量策略、限幅、telemetry 与可回放决策记录 |

## 16. 决策状态

已定：单一 canonical scene ownership；generation-safe identity；app 管 GPU 生命周期；architecture 管 renderer-independent contracts；screen-space 只是覆盖内信号；plan 必须解释拒绝/降级；以 oracle + GPU parity + image/performance benchmark 证明能力。

待以 spike/数据决定：稳定槽位表相对 dense upload 的真实收益阈值；cluster exact 与 stochastic path 的切换点；shadow provider 首发组合；BVH/scene representation 在目标硬件上的构建与 trace tradeoff；probe density/更新策略；时域去噪方案与历史长度；平台质量目标和内存配额。

任何待决项不得通过虚构默认数字伪装成已决策。先用短小可复现 benchmark 给出正确性、质量、时间、内存和实现复杂度，再更新 profile 与门槛。

## 参考资料

1. Epic Developer Community, *MegaLights in Unreal Engine*（固定采样、guiding、质量/噪声、ray tracing 与 VSM 成本差异）。
2. Epic Developer Community, *Lumen Global Illumination and Reflections*、*Lumen Technical Details*（GI/反射、screen trace 与后备 scene tracing）。
3. NVIDIA RTXDI SDK, *Integration Guide*（算法与 renderer 的材质/scene/G-buffer/API bridge 边界）。
4. Epic Developer Community, *Shadowing in Unreal Engine*；Unity Manual, *Adaptive Probe Volumes*（mobility、shadow provider 与作者工作流参考）。

