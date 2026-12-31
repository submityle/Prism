# Prism 材质系统 — 破坏性重构设计（v10 / OpenPBR Surface 规范参数化 · 开放 über · 每材质静态特化 · 无全局硬顶 · 无塌缩 · 四线正交 · 传递无关缓存 · 统一执行模型版）

> 状态：正式重构执行设计（允许破坏性重构；§17.7 光学组合保留现有 OpenPBR 资产与快路径）
> 面向版本：Prism 下一代原生渲染底座（`pkg/` workspace，Prism RHI / RenderGraph）
> Shader 语言：**WESL**（经 naga → WGSL/SPIR-V/Metal/DXIL），不引入 Slang
> 运行时后端：**wgpu**（Metal/Vulkan/D3D12/WebGPU/主机/移动全覆盖）
> 烘焙归属： 材质层栈烘焙（§6）与打包期瓣单态化（§5.4.2「打包即烘焙」）为 `OfflineShipped`；编辑器热重载预览走同一内核的进程内调度（`RuntimeDerived`），不允许编辑器专用近似分支。离线 DAG、缓存键与 DDC/CAS 归 `Prism Asset Build`（`prism_asset_build_design_zh.md` §2.7/§6.6）；逐项契约登记见 `prism_derived_data_contract_zh.md`（A3 / A4）。
> 本文依据：对 `pkg/prism_render_material`、`prism_render_shading`、`prism_render_scene/src/shaders/*.wesl`、`prism_render_architecture` 的静态阅读（以代码为准）
> 核心命题：**保留 OpenPBR Surface 快路径，沿同一条生产管线增加可编译的有序光学闭包（§17.7，本次重构必交付）。** 参数混合仍按 §6 烘焙；不可等价归约的光学层保留拓扑并静态编译，不在运行时解释作者图。模型开放不等于执行无界：导入、编译、产物及设备执行均须定界；不做隐式塌缩和逐像素预算裁剪。
> 规范参数化：**运行时 über 以 OpenPBR Surface（ASWF/Adobe/Autodesk 2024）为规范核心，Prism über 是 OpenPBR 的真超集**——`Prism über = OpenPBR Surface（全字段） ∪ { NPR_FACE 私有瓣 } ∪ { 开放词汇表后续瓣 }`。现有 7 瓣只是今天未补齐的实现子集；补齐缺口（thin_film 虹彩、coat/fuzz/subsurface 全字段等）是对开放词汇表的**加法扩充**，不是改架构。超集成立的三条硬约束见 §4.5（纯 OpenPBR 子集合规对拍 / 扩展位段隔离 / 向下投影）。NPR_FACE 作为 OpenPBR 之外的 Prism 私有瓣服务 NPR。
> 四线正交：**PBR / NPR / 混合 / 自定义不是四条管线，而是同一条 OpenPBR über 上的正交响应模式**，由 `axis.rs` 的 `illumination` 轴 + `render_class` + 可选 `custom_program` 钩子选择；共享同一套参数解包、per-tile 分类与降级。
> 最后更新：2026-12-03（动态输入、默认主帧、逐层图片、ParameterBlend、sampler/VT、显式足印、独立覆盖、终端 alpha、GPU 空洞续追踪及图资源保留见 §17.7.12–§17.7.33，运行证据见核验文档 §8.33–§8.52。自动 receiver/完整多事件足印、完整作者工具、GI 页需求/遮挡环境积分、不可变 submission、跨后端和生产预算仍未完成；已有性能采样 artifact 不等于预算通过。）
> 设计增订（2026-11-23）：§17.7 定义 Substrate 式光学组合；§18 保留历史实现证据。
> 分层模型更新（2026-12-03）：§17.7.36 已接通平滑显式界面的 view/light 方向上下文与辐射测度；粗糙角卷积、完整层间多次散射、绝对介质栈及独立 layered PT 整图仍未完成。
> 开发更新（2026-12-03）：方向性层栈 CPU/GPU、每层参数/纹理、动态光学源、跨资产共享入口、主世界图片、runtime 参数混合、GI 几何及解析灯、VT 反馈/NPOT mip、作者 sampler、显式足印、独立覆盖、终端 alpha 一致性、单次 GPU covered traversal、图资源保留、实例事务及作者编译报告已落地；模型和生产边界见 §17.7.8–§17.7.33，最新严格 Metal 及默认主帧证据见核验 §8.51–§8.52。材质只保留 ABI10，Native GI evaluator 只保留 ABI4（28-word ray/44-word hit）；mip artifact schema 3、PNG importer 4。L0–L3 整体仍未完成，图 pin 不等于提交字节冻结；各节保留原始失败与复验，不用局部通过替代完整矩阵交付。

---

## 0. 设计目标与非目标

### 目标（硬约束）
- **顶级次世代 AAA 质量**：PBR / NPR / 混合 / 自定义四条线皆一等公民，效果不设天花板。四线是**同一条 OpenPBR über 上的正交响应模式**（§3.5），不是四套管线。
- **规范参数化 = OpenPBR Surface**：运行时 über 的权威参数集采用 OpenPBR Surface（2024），作者端 MaterialX 节点图亦以 OpenPBR Surface 为目标 BSDF。现 7 瓣是其子集，缺口按开放词汇表加法补齐（§4.4）。
- **跨平台、工作量可定界**：复用同一管线；每材质求值工作量由编译期定界，帧成本按设备实测，不做逐像素预算裁剪。
- **易用**：美术用行业标准作者层（OpenPBR / MaterialX）+ 原型模板，不手搓内部 IR。
- **开放模型、有限执行**：不以固定瓣数或层数定义材质模型；导入、编译、ABI 与设备各有可诊断的准入限额（§17.7）。
- **一条线**：共用作者、资产发布、执行和合成契约；烘焙参数与编译光学拓扑不是两套生产管线。
- **不隐式简化拓扑**：默认缩放输入细节和采样质量；不动态砍瓣砍层。目标方案和替代资产须明确报告（§17.7）。
- **双线可测**：保留 CPU 金标准（`prism_render_shading`）+ WESL GPU twin 的**双线对拍**，作为确定性与回归门禁。
  > **口径（2026-10 实测修正）**：本文早期写作"**字节级**对拍"。经真机验证（`pkg/prism_render_material_gpu/tests/albedo_table_gpu_parity.rs`），GPU 有权把 `a + (b−a)·fx` 融合成 **FMA** 而 CPU 金标准不会，因此**算术类**结果在 CPU/GPU 之间**做不到逐位相等**（实测差 **1 ULP**，如 0.387934 vs 0.38793403）。所以本文此后：
  > - **布局/字节**（打包、解包、变长聚集、bit 域）——同源 codegen，**仍是逐字节相等**，相关表述保留"字节级"；
  > - **算术结果**（BSDF 响应、查表插值）——门禁按 **≤1 ULP** 或文档化的相对公差验收，"字节级对拍"在这类上下文一律读作"1 ULP 内对拍"。这是 FMA 契约的架构事实，不是回归。

### 非目标（主动不做）
- **不做 BSDF 塌缩阶梯**（offline/runtime 把多瓣合成少瓣）：有损、档位跳变、不可预期——明确否决。
- **不做 per-pixel 运行时预算裁剪**（Substrate 式动态砍瓣）：非确定、撞弱平台——明确否决。
- **不以固定层数定义模型**：输入配额和设备限额仍是强制准入条件。
- 不保留 ABI v4 / 旧 `MaterialRecord` / 旧 `MaterialGraph` 对外契约；**删除 `bevy_bridge.rs:40 lower_standard_material`** 这类"外部材质 1:1 直映"翻译层，统一走 OpenPBR Surface 导入烘焙（§4）。
- 不追求 RT 次级光线里 NPR 的物理正确。

> 静态特化给出单次求值的工作上界，不保证 GPU 耗时恒定；帧成本还取决于屏幕覆盖、波前分歧、缓存和带宽（§17.7.4）。

---

## 1. 现状基线（代码实测，作为重构起点）

| 事实 | 位置 | 说明 | 本次处理 |
|---|---|---|---|
| `MATERIAL_ABI_VERSION = 4` | `record.rs:7` | GPU header 契约版本 | bump 到 5（破坏性） |
| `MAX_MATERIAL_TEXTURES = 8` | `record.rs:8` | 纹理槽硬上限 | **删**，改 VT 页引用（§9） |
| `LobeMask::COUNT = 7` | `surface.rs` | EMISSION/CLEARCOAT/ANISOTROPY/SHEEN/SUBSURFACE/TRANSMISSION/**NPR_FACE** | 改为**开放 enum**（词汇表可增，mask 位宽留足），不作天花板 |
| 核心 12 words + 每 lobe 4 words，变长打包 | `surface.rs` | WESL `material_unpack.wesl::prism_unpack_surface` 字节级镜像 | 保留变长打包，去掉 COUNT 作为上限的语义 |
| `MAX_CLOSURE_SLAB_DEPTH = 4`，仅 Mix/Layer 计深度 | `ir.rs:9` / `slab_depth()` | 超限 → `ClosureSlabTooDeep` | **删**，运行时无闭包图,无需定界 |
| 9-way 着色分类（prefix-sum/scatter，无 readback） | `classification.rs` / `material_classification.wesl` | `classify_count → prefix_classes → scatter_work` 共享 ABI | 保留，不加 tier 维度 |
| 虚拟纹理地基已存在 | `texture_streaming/{indirection,residency,feedback,scheduler,pool}.rs` | 页表（`PAGE_TABLE_ENTRY_WORDS=4`，二分可查）+ 残留表状态机 | 复用，承接距离 LOD |
| 正交轴 + `SpecializationId` | `axis.rs` | illumination[0..8] / closure_mask[8..40] / render_class[40..48] | 保留，不放 tier |
| 7 瓣 über = OpenPBR Surface 子集 | `surface.rs` | 核心 base/metallic/roughness/reflectance + 6 可选瓣(coat/aniso/sheen/sss/transmission/emission) 近似 OpenPBR 的 base/specular/coat/fuzz/subsurface/transmission/emission | 规范化到 OpenPBR Surface，缺字段加法补齐（§4.4） |
| `Illumination` 四值轴 | `axis.rs:24` | Lit(0)/Stylized(1)/Unlit(2)/Custom(3)；注释明示 Stylized 是**轴上的值**，非竞争着色模型 | 作为 PBR/NPR/自定义四线的正交选择器（§3.5） |
| `lower_standard_material`（Bevy StandardMaterial→Record 1:1 直映） | `bevy_bridge.rs:40` | 外部材质翻译层 | **删**，外部材质统一经 OpenPBR Surface 导入烘焙（§4） |

**两条线的问题（本次重构要消灭的）**：
1. **固定线**：Mix/Layer 深度硬顶 ≤4，超限校验拒绝（人为天花板）；
2. **不固定线**：über lobe + 算术 + 其它 closure 不计数，图本身无界，lowering 时静默收口进 7-lobe ABI。

历史重构将两套机制收敛到 OpenPBR 参数快路径。增订方案延续「运行时不解释作者图」的约束，但不再要求光学拓扑烘焙成单块；不能等价归约的图编译成经过预算准入的静态程序（§17.7）。

---

## 2. 对标优秀项目（借鉴点与取舍）

| 项目 / 技术 | 借鉴点 | Prism 取舍 |
|---|---|---|
| **Frostbite 分层材质** | 层栈在**烘焙/纹理空间**解析成单一参数集 + 遮罩，运行时不留图，层数天然不限 | **核心借鉴**：分层 = 同参数化 über 的无损 lerp，任意层数归一成逐纹素参数 |
| **Google Filament** | uber + 内建能量补偿 + 移动/Web 友好 | 取其单一 über 模型族 + 能量守恒，但去掉固定瓣数的天花板 |
| **UE5 Nanite / vis-buffer** | 逐 tile 材质分类，波前一致 | 直接复用（`classification.rs` 已有 9-way），性能地基 |
| **UE Virtual Texturing / idTech MegaTexture** | 虚拟纹理，距离 LOD 靠 mip 预过滤 | 复用现有 `texture_streaming`，距离降级全靠纹理，模型不变 |
| **UE 材质 permutation / Filament variant** | 按特征静态特化 shader，无运行时动态分支预算 | **核心借鉴**：每材质编译期特化成确切瓣集；这是"无界但确定"的实现 |
| **Activision 多散射 GGX（Turquin/Kulla-Conty）** | 高 roughness 能量守恒 | BSDF 必补项 + furnace CI |
| **Toksvig / LEAN / 高光抗锯齿** | 法线细节 → 等效 roughness | 距离细节丢失用它补，**取代**法线塌缩 |
| **OpenPBR Surface + MaterialX** | 2024 统一 BSDF + 作者标准，分组词汇表开放，可扩展 | **核心借鉴**：作者前端 + **运行时 über 的权威参数化**；现 7 瓣是其子集，缺口加法补齐（§4.4）|
| **UE5 Substrate** | 表面单元与组合运算、可扩展材质模型 | 借鉴光学组合语义；不复制像素存储布局、逐像素预算裁剪和隐式塌缩（§17.7） |

**一句话**：作者图按语义生成 OpenPBR 参数快路径或保留层序的专用光学程序，两者共用统一执行与合成；PBR/NPR/混合/自定义仍是正交响应模式，不是光学层运算。

---

## 3. 三层架构总览

下图描述既有 OpenPBR 单块快路径。「无界」仅指词汇表可扩展；光学拓扑静态编译和目标配额见 §17.7。

```
┌─────────────────────────────────────────────────────────────┐
│ 作者层 (Authoring)  —  prism_render_material_authoring (新)   │
│  OpenPBR Surface 参数集 / MaterialX 节点图 / archetype 模板   │
│  作者端无界：层数/节点不限，lobe 词汇表可扩展                 │
└───────────────────────────┬─────────────────────────────────┘
                            │ import/bake：解析分层 → über 参数 + 遮罩纹理
┌───────────────────────────▼─────────────────────────────────┐
│ 烘焙层 (Bake)  —  prism_render_material (重构)                │
│  层栈（任意层数）→ 纹理空间逐纹素混合（同参数化 lerp，无损）  │
│  产出：开放 über 参数块（变长）+ VT 页引用 + lobe_mask        │
│  按材质声明的瓣集生成静态置换 key，无 tier、无全局 MAX        │
└───────────────────────────┬─────────────────────────────────┘
                            │ 开放 ABI v6（变长 über 参数块；纹理 VT 行元数据）
┌───────────────────────────▼─────────────────────────────────┐
│ 运行层 (Runtime)  —  prism_render_scene / prism_render_arch   │
│  vis-buffer per-tile 9-way 分类（已有）→ 波前一致 über 着色   │
│  每材质跑它编译期特化的确切瓣集（无运行时动态砍瓣）           │
│  距离 LOD = VT mip 预过滤 + 高光抗锯齿；贵瓣采样数按画质缩放   │
│  瓣数/特征在距离上恒定；绝无运行时瓣/层塌缩                   │
└─────────────────────────────────────────────────────────────┘
```

核心不变量：
- **一条生产管线**：运行时不解释作者图。
- **有限执行**：每材质静态特化，按目标能力做准入，不做逐像素预算裁剪。
- **显式缩放**：默认纹理预过滤、高光抗锯齿与采样缩放不改拓扑；保层序近似须经目标验证。
- **区分分层语义**：参数层栈可烘焙为单块；有序光学层不能证明等价即保留拓扑。

---

## 3.5 四条线：PBR / NPR / 混合 / 自定义（一条 über 上的正交响应，不是四条管线）

> 这是对"一条线"的澄清，不是回退。**线 = 管线；模式 = 响应。** 四种外观需求共享同一条 OpenPBR über + 同一 per-tile 分类 + 同一降级，差异只在"用这些输入算什么光照响应"，由 `axis.rs::Illumination` 轴（Lit/Stylized/Unlit/Custom，代码实测四值）+ `render_class` + 可选 `custom_program` 选择。

| 线 | 轴选择（代码） | 作者层（OpenPBR Surface +） | 烘焙产物 | 运行时响应 | 降级 |
|---|---|---|---|---|---|
| **PBR 物理** | `Illumination::Lit(0)` | OpenPBR 全瓣参数 | OpenPBR über 块 + lobe_mask | 能量守恒 BSDF（多散射 GGX、菲涅尔、瓣叠加） | VT mip + 高光抗锯齿 + 采样缩放（§7） |
| **NPR 风格化** | `Illumination::Stylized(1)` | OpenPBR base + Prism 私有 NPR_FACE 瓣 + ramp/描边参数 | 同 über 块 + NPR_FACE 瓣 + ramp LUT(VT 页) | ramp 量化 / SDF 面阴影 / 描边：对**同一光照输入**的非物理响应 | ramp LUT mip；描边宽随距离；瓣集恒定 |
| **混合 Hybrid** | 逐材质/逐区域 `illumination`（PBR 底 + NPR 覆盖，遮罩选择） | 两套响应参数并存 + 选择遮罩 | 单一 über，illumination 可按区域切 | per-tile 分类把 Lit/Stylized 分到不同波前，避免发散 | 两路各自无损降级，合成相加 |
| **自定义 Custom** | `Illumination::Custom(3)` + `custom_program` 句柄 | 作者挂自定义 WESL 片段/子图（编译期编入置换） | über 参数 + `custom_program` id | 走自定义着色入口，仍**复用 OpenPBR über 解包 + per-tile 分类** | 自定义程序声明自己的采样缩放钩子 |

**统一不变量（四线共享，不复制管线）**：
- 同一 **OpenPBR über 参数解包**（`material_unpack.wesl::prism_unpack_surface`，变长、mask 驱动）。
- 同一 **per-tile 9-way 分类**（`classification.rs` 已含 `Npr` / `Custom` 类，`material_classification.wesl` prefix-sum/scatter，无 readback）。
- 同一 **降级**（VT mip + 高光抗锯齿 + 静态置换 + 采样缩放，无损、无塌缩、无 per-pixel 裁剪）。
- 同一 **双线对拍**（CPU 金标准 + WESL twin），四线响应各自进回归门禁。

**为什么不拆成四条管线**：拆管线会复制解包/分类/降级/对拍四套基础设施，permutation 与维护成本翻倍，且混合线需要在同一画面里逐区域切换——四管线反而要跨管线合成。正交轴方案下，混合只是"同一 über 的 illumination 逐纹素/逐区域取值"，per-tile 分类天然处理波前发散。这正是 `axis.rs` 注释"Stylized 是 illumination 轴上的值、不是竞争着色模型"的工程含义。

---

### 3.5.1 PBR 物理线（深化：性能 / 效果 / 易用）

> 对标 **Frostbite**（Lagarde/de Rousiers 统一 PBR）、**Filament**（Google 文档级 BRDF 规范）、**Activision/Kulla-Conty 多散射能量补偿**、**Belcour-Barla 薄膜虹彩**。目标：能量守恒、远近稳定、跨平台确定。

- **效果（必达物理项，进 §10 CI 门禁）**：
  - 多散射 GGX 能量补偿（Kulla-Conty 2017 解析近似 / Activision 查表），高糙度金属不发黑；
  - coat 分层含吸收与色移（OpenPBR `coat_color/coat_ior/coat_darkening`，§4.4），湿表面/车漆正确变暗；
  - 各向异性（Burley GGX，`anisotropy/anisotropy_rotation`）、sheen（Estévez-Kulla charlie 布料）、SSS（Christensen-Burley 可分离近似）；
  - thin_film 虹彩（Belcour-Barla 2017）作为开放词汇表首个新瓣（§4.4/§10）。
- **性能**：多散射/IBL 全走**预积分 LUT 或解析近似**（一次查表，不迭代）；coat 二层但未用则编译期静态置换掉（§8）；远处 **Toksvig/LEAN** 把法线细节转等效 roughness 消闪烁（§10）；视角无关项（diffuse/irradiance/SSS 漫透）可进 §14.3 对象空间缓存，高光走 split-sum 屏幕空间。
- **易用**：`Metal/Skin/Glass/CarPaint/Water` archetype 填参（§4.2），OpenPBR 全字段作者端可见；furnace 白炉子 CI 守能量守恒，美术改参不破物理。

### 3.5.2 NPR 风格化线（深化：性能 / 效果 / 易用）

> 对标 **Arc System Works《Guilty Gear Xrd》**（顶点色控阴影 / 法线编辑 / 背面挤出描边）、**miHoYo《原神》**（ramp 图集 / matcap 金属 / SDF 面阴影）、**UE Toon / Blender NPR**。目标：风格可控且与同一 über 光照输入解耦，不另造 NPR 管线。

- **效果**：
  - **光照量化 ramp**：缓存"量化前的连续辐照度"（N·L 带状化前），采样期查 ramp LUT 施加量化曲线——连续量缓存更稳、避免档边闪烁（§14.3 已定此切分）；
  - **SDF 面阴影（NPR_FACE 瓣，`surface.rs::softness`）**：miHoYo 式脸部阴影随光照方位平滑过渡；NPR_FACE 是 **OpenPBR 之外的 Prism 私有瓣**（§4.4），由 `Illumination::Stylized(1)` 消费；
  - **描边**：屏幕空间几何（背面挤出 / 后处理法线·深度边缘），**永远屏幕空间**，宽度随距离收敛；
  - **风格化高光**：阶跃锐边 / matcap / Kajiya-Kay 发丝各向异性高光。
- **性能**：ramp/matcap/NPR_FACE 均为 **LUT 或单张贴图采样**（廉价）；量化在采样期逐像素查表（便宜且防档跳）；描边为一次后处理；NPR 可缓存项（ramp 输入辐照度、材质色、面阴影采样）进 §14.3，描边与锐边高光屏幕空间。**不变量：PBR/NPR 精度从架构上就一致，无按线特判**——缓存只存传递无关的感知均匀入射辐照度（四线共用一份，§14.3/§14.8），ramp/BRDF 等响应全在采样期施加；NPR 台阶锐度由采样期对解码辐照度的屏幕梯度做解析抗锯齿生成，**与缓存位深解耦**（§14.8），故既不降 NPR 精度、PBR/NPR 又走同一条路径。降级（§7）只作用于采样数/纹理 mip，不碰响应质量。
- **易用**：`Toon` archetype；ramp 曲线美术可画、matcap 直给贴图；描边参数与物理参数解耦互不污染；美术不碰 BSDF 也能出稳定风格。

### 3.5.3 混合线（深化：性能 / 效果 / 易用）

> 对标 **UE 多 ShadingModel 混排 / `ShadingModelFromMaterialExpression`**、写实场景 + 卡通角色同屏。目标：一个画面内 PBR 与 NPR 响应共存，仍是一条 über。

- **效果**：逐材质 / 逐区域 `illumination` 取值（PBR 底 + NPR 覆盖，遮罩选择），同一 über 块里按区域切响应，支持"写实环境 + 风格化主角"。
- **性能（关键）**：**per-tile 9-way 分类**（`classification.rs` 已含 `Npr/Custom`，`material_classification.wesl` prefix-sum/scatter 无 readback）把 Lit/Stylized **分到不同波前**，消除 warp 内分支发散——这是混合高性能的根（对标 Nanite 材质 per-tile classify）。缓存层按 `illumination` 分通道存，命中与否不破坏一致性（§14.3）。
- **易用**：美术画 `illumination` 遮罩即可；合成期按遮罩相加；无需跨管线合成，无额外作者心智。

### 3.5.4 自定义线（深化：性能 / 效果 / 易用）

> 对标 **UE Custom HLSL node / Material Function / 自定义 ShadingModel**、**Unity ShaderGraph Custom Function**。目标：开放逃生舱口，但不破一条线的解包/分类/降级/对拍基建。

- **效果**：作者挂自定义 WESL 片段/子图，**编译期编入置换**；仍复用 OpenPBR über 解包（`material_unpack.wesl`）+ per-tile 分类，自定义只替换"用输入算什么响应"。
- **采样期响应契约**（与 §14.9/§16 统一）：缓存只存传递无关入射辐照度，自定义程序实现 `respond_custom(surface, inc, aux, view)`（采样期响应，必实现）/ 可选 `shade_cacheable_aux(surface, light_env)`（声明额外视角无关量进缓存）；**不实现 `respond_custom` → 自动全屏幕空间安全退化**。
- **性能**：编译期编入=静态置换，无运行时解释；自定义声明自己的采样缩放钩子（§7）与 cacheable 切分（§14），默认不拖慢其它三线。
- **易用**：节点图或片段两种入口；默认安全（屏幕空间、无需懂缓存）；契约为 opt-in 加速，渐进采用。
- **升级为 PCM 扩展点**：自定义线不再是“唯一逃生舱口 + 硬编码 `custom_program` 句柄”，而是 **PCM（§5）里 response-mode/custom 一类扩展点**；`respond_custom`/`shade_cacheable_aux` 契约升为该 kind 的类型化 hook，受限 Rust 瓣（§5.4.1，`proc-macro → WESL`，CPU 金标准即原生 Rust）自动获双线对拍（裸 WESL 为 `golden="none"` 的不安全逃生口，仅烘焙期）。

### 3.5.5 四线共享：性能 / 效果 / 易用总矩阵与治理

| 维度 | PBR | NPR | 混合 | 自定义 |
|---|---|---|---|---|
| **效果关键项** | 多散射 GGX / coat 分层 / 虹彩 | ramp 量化 / SDF 面阴影 / 描边 | 区域级 PBR⊕NPR 共存 | 作者定义响应 |
| **性能手段** | LUT/解析近似 + Toksvig + split-sum | LUT/matcap + 后处理描边 | per-tile 分波前消发散 | 静态置换编入 + 契约切分 |
| **§14 缓存切分** | diffuse/irradiance/SSS 缓存，高光屏幕 | ramp 输入辐照度/面阴影缓存，描边屏幕 | 按 illumination 分通道缓存 | 契约声明 cacheable，否则屏幕 |
| **易用入口** | Metal/Skin/Glass… archetype | Toon archetype + ramp 曲线 | illumination 遮罩 | 节点图/WESL 片段 |
| **对拍门禁** | furnace + 字节对拍 | ramp/面阴影响应对拍 | 分区域各自对拍 | 自定义输出对拍 |

**治理（四线不加管线维度）**：四线共享同一 permutation 池，键是 `axis.rs::SpecializationId`（`illumination[0..8]` / `closure_mask[8..40]` / `render_class[40..48]`，**无 tier**）；NPR/Custom 只是 `illumination` 值与 `render_class`/`custom_program` 的取值，不新增管线轴。permutation 成本由内容哈希去重 + archetype 聚类 + 按需异步编译 + 全瓣 über 回退吸收（§8.4）。**四线正交、一条基建**：解包/分类/降级/对拍/缓存五套地基只建一次。

---

## 4. 作者层：OpenPBR / MaterialX 前端（易用 + "无界"的落点）

### 4.1 新 crate `prism_render_material_authoring`
- 输入：OpenPBR Surface 参数集或 MaterialX 节点图（`.mtlx`）；在导入配额内使用可扩展词汇表。
- 输出：参数烘焙输入，或保留拓扑的光学组合编译输入（§17.7）。
- OpenPBR 与现 über 近乎一一对应（base/specular→core，coat→CLEARCOAT，fuzz→SHEEN，subsurface→SUBSURFACE，transmission→TRANSMISSION，anisotropy→ANISOTROPY，emission→EMISSION，Prism 扩展 NPR_FACE 给 NPR）；**新瓣可作为开放词汇表的一等成员加入**，不必塞进固定槽。

### 4.2 archetype 模板
预置 `Metal / Skin / Cloth / Glass / Foliage / Toon / CarPaint / Water`，美术选模板填参，不从空图搭。模板也作为**置换聚类锚点**（见 §8.4），把常见瓣集组合收敛成少量热门 permutation。

### 4.3 开放词汇表与有限执行
参数混合按 §6 烘焙；光学组合按 §17.7 静态编译。共用以下约束：
- 只有在类型、资源与成本校验后才生成目标产物；
- 编译期估算工作上界，帧成本按目标硬件验证；
- 不做运行时逐像素砍瓣，允许明确且经验证的目标近似。

### 4.4 OpenPBR Surface 规范映射与补瓣（加法，不改架构；终态为 OpenPBR 超集）

运行时 über 以 **OpenPBR Surface** 为规范核心，终态是其**真超集**：`Prism über = OpenPBR Surface（全字段） ∪ { NPR_FACE } ∪ { 开放词汇表后续瓣 }`。现 `surface.rs` 的核心 12 words + 7 瓣只是今天未补齐的**实现子集**；补齐 = 把现有 4-word lobe 扩成 OpenPBR 全字段 lobe，走变长打包 + 静态置换，**是加法，不改模型族**。补齐完成后，OpenPBR 字段构成超集的「规范核心区」，NPR_FACE / 后续开放瓣构成「Prism 扩展区」（位段划分见 §4.5）。

> ⚠️ **本节的对账基线已修正**：此前这里的表是手写的近似，与规范原文有出入（例如把 `subsurface_radius` 记成 vec3、漏了 `subsurface_radius_scale`、把 `transmission_scatter` 当 f32），据此得出的"补齐"是**自证式**的。下面的表改为**逐参数**对照 `AcademySoftwareFoundation/OpenPBR` 的 `parametrization` 表（v1.1.1；1.1.1 相对 1.1 只有说明性修改，**无新增参数**）。**判定"纯 OpenPBR 子集"以本表为准**。

| 规范组 | 规范参数（v1.1.1） | 类型 | Prism 对应 | 状态 |
|---|---|---|---|---|
| **Base** | `base_weight` | float | `base_weight` | ✅ |
| | `base_color` | color3 | `base_color`（vec4，w 为 alpha） | ✅ 默认 `(0.8, 0.8, 0.8)`（P1-f2 对齐；alpha 是 Prism 覆盖率通道，默认 1） |
| | `base_metalness` | float | `base_metalness`（本轮改名） | ✅ |
| | `base_diffuse_roughness` | float | `base_diffuse_roughness`（本轮改名） | ✅ |
| **Specular** | `specular_weight` | float | `specular_weight` | ✅ |
| | `specular_color` | color3 | `specular_color` | ✅ |
| | `specular_roughness` | float | `specular_roughness`（本轮改名） | ✅ 默认 `0.3`（P1-f2 对齐） |
| | `specular_roughness_anisotropy` | float [0,1] | ANISOTROPY 瓣：schema/ABI 标识符 `specular_roughness_anisotropy`（值域 [0,1]），解码后的 Prism 字段经 `surface_field` 保留短名 `anisotropy`；方向来自 `geometry_tangent`，`anisotropy_rotation` 是 Prism 扩展 | ✅ 标识符 + 值域 + **伸长公式**（本轮对齐）：用规范 `openpbr-anisotropy-formula` `α_t = r²·sqrt(2/(1+(1−a)²))`、`α_b = (1−a)·α_t` 取代旧的 Disney `aspect` 映射；`a == 0` 逐位退化为各向同性。base specular 与 coat 共用同一映射 |
| | `specular_ior` | float | `specular_ior` | ✅ |
| **Transmission** | `transmission_weight` | float | `transmission_weight`（本轮改名） | ✅ |
| | `transmission_color` | color3 | `transmission_color` | ✅ |
| | `transmission_depth` | float（length） | schema/ABI 标识符 `transmission_depth`，解码后的 Prism 字段经 `surface_field` 保留 `thickness` | ✅ 标识符 + **行为**（本轮对齐）：规范语义"到达 `transmission_color` 的参考长度"，`depth==1` 在单位路径上恰好给出该 tint、`depth` 越大同一单位路径吸收越少、`depth==0` 走规范的**非物理 tint** 分支。实时瓣无场景单位路径，故**显式约定路径 = 1 场景单位**（`T = slab_color^(1/depth)`），单位口径写在 `SurfaceSample` 文档里 |
| | `transmission_scatter` | color3 | `transmission_scatter`（vec4，w 未用） | ✅（本轮修正类型） |
| | `transmission_scatter_anisotropy` | float [-1,1] | `transmission_scatter_anisotropy` | ✅（本轮新增） |
| | `transmission_dispersion_scale` | float | `transmission_dispersion_scale`（本轮改名） | ✅ |
| | `transmission_dispersion_abbe_number` | float（默认 20） | `transmission_dispersion_abbe_number` | ✅（本轮新增，色散改由 Abbe 推导） |
| **Subsurface** | `subsurface_weight` | float | `subsurface_weight`（本轮改名） | ✅ |
| | `subsurface_color` | color3 | `subsurface_color` | ✅ 默认 `(0.8, 0.8, 0.8)`（P1-f2 对齐） |
| | `subsurface_radius` | float（length） | `subsurface_radius`（float；本实时瓣无场景距离尺度，作相对值） | ✅（本轮拆出） |
| | `subsurface_radius_scale` | color3 | `subsurface_radius_scale`（vec4，w 未用） | ✅（本轮新增，默认 `(1.0, 0.5, 0.25)` 与规范一致） |
| | `subsurface_scatter_anisotropy` | float [-1,1] | `subsurface_scatter_anisotropy`（本轮改名） | ✅ |
| **Coat** | `coat_weight` / `coat_color` / `coat_roughness` / `coat_roughness_anisotropy` / `coat_ior` / `coat_darkening` | — | 全部同名（`coat_weight` / `coat_roughness` 本轮改名） | ✅ 默认值 `coat_roughness 0` / `coat_ior 1.6` / `coat_darkening 1`（P1-f2 对齐） |
| **Fuzz** | `fuzz_weight` / `fuzz_color` / `fuzz_roughness` | — | `fuzz_weight`（本轮改名）/ `fuzz_color` / `fuzz_roughness` | ✅ |
| **Emission** | `emission_luminance` | float（nits） | `emission_luminance`（默认 `0`；乘积语义与规范一致） | ✅（默认 `0` + `emission_color` 默认白，P1-f2 对齐；中性面零辐亮度） |
| | `emission_color` | color3 | `emission_color`（本轮改名） | ✅ |
| **Thin-film** | `thin_film_weight` / `thin_film_thickness` / `thin_film_ior` | float×3 | 新增 `thin_film` **瓣**（KHR, slot 6）→ shade-time `iridescence*`（µm→nm 换算） | ✅（本轮落地为 ABI 瓣并接到 Airy BSDF） |
| **Geometry** | `geometry_opacity` | float | `geometry_opacity`（复用一个 core 填充字，乘进 alpha） | ✅（本轮新增为独立字段） |
| | `geometry_thin_walled` | boolean | schema/ABI 标识符 `geometry_thin_walled`（规范是 boolean，这里用 `f32` 0/1 打包进 core word）；解码后的 Prism 字段经 `surface_field` 保留 `thin_walled` | ✅（标识符 + 行为） |
| | `geometry_normal` / `geometry_tangent` / `geometry_coat_normal` / `geometry_coat_tangent` | vector3 | **shade-time 输入**（非材质参数）：`ShadingFrame.{normal,tangent}` / `SurfaceSample.coat_normal` / `SurfaceSample.coat_tangent` | ✅（由网格/法线图在着色期提供；`coat_tangent` 本轮补上） |
| **（规范之外）** | — | — | `npr_face`（`npr_face_softness`，NPR 线的 SDF 面阴影）、`anisotropy_rotation`、`ambient_occlusion`、`normal_scale`、`alpha_cutoff`、`transmission_depth`（规范标识符，实时瓣把「路径 = 1 场景单位」作为显式口径） | Prism 扩展区，计入超集 |

**结论（code-truth）**：**规范参数已全部有对应物，标识符与行为已全部对齐规范；剩余只有一批「刻意保留的默认值偏差」。** 已对齐（名字 + 含义 + 公式）：`base_weight` / `base_color` / `base_metalness` / `base_diffuse_roughness` / `specular_weight` / `specular_color` / `specular_roughness` / **`specular_roughness_anisotropy`（标识符 + [0,1] + 规范 `openpbr-anisotropy-formula` 伸长公式，base/coat 共用，`a==0` 逐位各向同性）** / `specular_ior` / `transmission_weight` / `transmission_color` / **`transmission_depth`（路径=1 场景单位口径下的完整规范语义，含 `depth==0` 非物理 tint）** / `transmission_scatter`(color3) / `transmission_scatter_anisotropy` / `transmission_dispersion_scale` / `transmission_dispersion_abbe_number` / `subsurface_weight` / `subsurface_color` / `subsurface_radius`(float) / `subsurface_radius_scale`(color3) / `subsurface_scatter_anisotropy` / `coat_weight` / `coat_color` / `coat_roughness` / `coat_roughness_anisotropy` / `coat_ior` / `coat_darkening` / `fuzz_weight` / `fuzz_color` / `fuzz_roughness` / `emission_color` / `emission_luminance` / **thin-film 全 3 项（ABI 瓣）** / `geometry_opacity` / `geometry_thin_walled` / 四个 geometry 向量字段（shade-time 输入）。

**默认值也已对齐（P1-f2，本轮）**：机器比对发现 **8** 处 `default` 偏差（`base_color`、`specular_roughness`、`coat_roughness`、`coat_ior`、`coat_darkening`、`subsurface_color`、`emission_luminance`、`emission_color`），现已把 schema `default` ↔ `GpuSurfaceParameters::default` ↔ 各 lobe/`SurfaceSample::default` 四处同步到规范默认值（`emission_color` 白 × `emission_luminance` 0 = 零辐亮度，与规范同构）。**副作用暴露并修掉了一个真实 bug**：CPU resolve 桥接只做了 `surface.emissive = sampled.emissive`，漏乘 `emission_luminance`，与 WESL twin（`shading_resolve.wesl` 里乘了）**行为不一致**——旧默认（luminance=1）把它掩盖了，新默认（luminance=0）当场暴露。已按 WESL 口径修正并加回归测试 `resolved_pixel_scales_emission_by_luminance`。

要点：
- **开放词汇表让补瓣是加法**：新字段扩进对应 lobe 的变长块，位掩码/静态置换天然容纳，老材质不受影响（它们的 lobe_mask 不含新位）。
- **thin_film 作为开放瓣的首个落地示例**（§10）：验证"新物理项 = 新 lobe 进词汇表"的扩展路径。
- **NPR_FACE 保持 OpenPBR 外**：OpenPBR 是物理 BSDF 标准，不含 NPR；NPR_FACE 作为 Prism 私有瓣，由 `Illumination::Stylized` 线消费（§3.5），与 OpenPBR 物理瓣在同一 über 块里共存。
- **删 `lower_standard_material`**（✅ 已落地，见 §13.a）：外部材质（含 Bevy `StandardMaterial`、glTF）统一经 OpenPBR Surface 导入器映射，不再逐格式写 1:1 翻译层。
- **超集 = PCM 的一个 kind**：OpenPBR 补瓣只是 `kind=lobe` 的加法扩展；完整的九类扩展点能力基座（瓣只是其一）见 §5。

### 4.5 超集成立的三条硬约束（把"是超集"从口号变成可验证契约）

"Prism über 是 OpenPBR 超集"要可验证、可维护，必须满足三条硬约束，缺一则退化为"又一个私有材质模型"：

1. **纯 OpenPBR 子集合规对拍（Conformance Gate）**：对"只用 OpenPBR 字段、不含任何 Prism 扩展位"的材质，Prism 运行时的 BSDF 响应必须与 OpenPBR 参考实现（ASWF `OpenPBR` reference / MaterialX 节点）在 furnace + 定向光对拍下一致（**算术类 ≤1 ULP**，见开篇口径；布局类才要求逐字节）。这进 CI 门禁（§10）——证明"关掉扩展，Prism 就是标准 OpenPBR"，这是"真超集"的充要前提。

   **已落地（code-truth，2026-10 P2-f 第一片）**：门禁的**两层**各自到位——① **参数块层**：`prism_render_material::openpbr_conformance` 断言"只含 `KHR` 位的材质是 `project_to_openpbr` 的不动点"（结构不变量）；② **响应层**：`prism_render_shading::openpbr_reference` 是**从规范逐式转写**的独立 oracle（GGX NDF 各向同性/各向异性、Heitz-2014 高度相关 Smith、`openpbr-anisotropy-formula` 宽度映射、`unmodulated_fresnel`/`modulated_ior` 与 Walter-2007 精确介电 Fresnel），**与本仓实时着色器零共享代码**——若复用实时 helper 就只是"自证"，这正是该门禁要消灭的失效模式。`conformance::base_dielectric_fresnel_matches_the_openpbr_reference` 在 5 个 IOR × 4 个 `specular_weight` × 2 个 tint × 7 个入射角上把实时求值对着 oracle 卡到 `1e-4`。

   **该门禁当场抓到并修掉一个真实偏差**：实时瓣此前用 **Schlick** 近似基底介电 Fresnel，且把 `specular_weight` 当作 `F0` 的线性缩放——于是 `specular_weight == 0` 时掠射角仍收敛到全反射（"幽灵边缘"），与规范"ξ_s=0 即界面消失、F≡0"直接冲突；对照 oracle 的最大偏差达 **0.904**。现已改为规范口径：`η′ = (1+ε)/(1−ε)`、`ε = sgn(η−1)·√(ξ_s F_s)`，再喂 Walter-2007 精确 Fresnel（CPU 与 WESL 双线同改）。

   **第二片（同轮）**：金属分支也抓到了偏差——实时瓣用 `base_color` 的裸 Schlick，而规范是 **F82-tint**（Kutz 2021 / Hoffman 2019）：`F0 = base_weight·base_color`、掠射边缘由 `specular_color` 在 `μ̄ = 1/7` 处 tint、整体再乘 `specular_weight`。现已按规范落地（CPU `base_metal_fresnel_rgb` + WESL `brdf_base_metal_fresnel_rgb`），并加 `base_metal_fresnel_matches_the_openpbr_reference` 对拍（含 `F82(μ̄) ≡ specular_color·F_Schlick(μ̄)` 这条定义性质）。

   **第三片（同轮）**：coat 的**暗化**也按规范重写——实时侧原来的 `1 − C·δ·F(μ_o)` 是个启发式，规范给的是 `modulated_darkening_factor` `lerp(1, Δ, C·δ)`，其中 `Δ = (1 − K)/(1 − E_b·K)`（`general_darkening_formula`）、`K = lerp(K_s, K_r, r_b)`（`internal_diffuse_reflection_coefficient_for_general_base`）、`K_r = 1 − (1 − E_F(η_c))/η_c²`、`K_s = F(μ_o, η_c)`，`E_F` 用规范给的闭式拟合 `ln((10893η − 1438.2)/(−774.4η² + 10212η + 1))`（`η<1` 走互易式），`r_b` 走 `dielectric_roughness_estimate` / `base_roughness_estimate` 的粗糙度估计。CPU + WESL 双线同改（WESL 不允许递归，`E_F` 的 `η≥1` 分支拆成独立函数）。**行为变化是刻意的**：规范口径下靛油/清漆对漫反射基底的暗化明显强于旧启发式（示例：`E_b=0.4, η_c=1.6, r_b≈0.98` 时 `Δ≈0.49`），已有测试按规范语义重基线（`coat_adds_glint_at_peak` 改为用 `δ=0` 隔离镜面高光，因为默认 `δ=1` 时 coat 拿走的内部反射能量可以超过它加回的高光）。

   **第四片（同轮）**：coat 的 **视角相关吸收** 与 **roughening** 落地，并**修掉一处方向性错误**——规范明说 `coat_color` 是**吸收介质**的透射率、染的是**基底**，"the specular reflection from the coat itself is **not** tinted"；Prism 之前恰好反过来（染 coat 高光、不染基底）。现已改为：高光不带 tint，基底乘两路透射率 `coat_color^((1/μᵗᵢ + 1/μᵗₒ)/2)`（`μᵗ = sqrt(1 − (1 − μ²)/η²_ca)`，coat_color 是**两路**法向透射率所以指数减半；TIR 的路径无穷长 ⇒ 透射 0），并用 `lerp(1, ·, C)` 保证 `C=0` 恒等（不透支无 coat 的位等价）。roughening 为规范卷积 `r'_B = lerp(r_B, min(1, r_B⁴ + 2r_C⁴)^¼, C)`，喂给基底镜面 NDF。

   **第五片（同轮）**：`specular_ior_ratio`（规范 + TIR 修正）落地——有 coat 时基底介电的**环境比**变成 `η_s = lerp(n_b/n_a, η_bc_fixed, C)`；规范明说朴素的 `n_b/n_c` 会让折射进致密 coat 的光线"越过临界角"照到基底，产生掠射亮环，所以 `n_c > n_b` 时**把比值反过来**用 `n_c/n_b`（`specular_ior_ratio_with_tir_fix`），结果恒 `≥ 1`、`C=0` 精确等于 `specular_ior`。顺带修掉一处**双线漂移**：`clearcoat` shading class 的基底瓣此前还是老的 **Schlick + `dielectric_f0`** 路径，而 principled 瓣上一轮已换成"精确 Fresnel + F82-tint"——两个基底现在共用同一对函数（`base_dielectric_fresnel_rgb` / `base_metal_fresnel_rgb`），Clearcoat class 不再落后。

   **第六片（同轮）白炉门禁 + EON 能量补偿（并发现一处规范 erratum）**：把规范 §*Testing* 明列的**白炉测试**做成响应层门禁（半球数值积分 `∫f·(n·l)dω`，规范列出应当通过的配置）。它当场证明了两件事：
   - **`base_diffuse_roughness` 的漫反射在丢能量**：白基底 + `diffuse_roughness = 1` 只反射 **0.577**。根因是只实现了 `FON_brdf`（Fujii Oren-Nayar）而**漏了 `EON_comp` 的互易多次散射补偿项**——规范正是为"白炉必须通过"而定义它。
   - **实现路径不靠发明拟合**：`EON_comp` 需要 `Ê_ON(μ,σ)` 与 `⟨Ê_ON⟩(σ)`；规范说这些"可解析求得"但把拟合推给 [Portsmouth2024]。Prism 改为**对规范自己的 `FON_brdf` 方程做确定性数值积分**，把结果烘成 17×9 表（`eon_albedo_table.rs` + `brdf.wesl` 内联镜像，`eon_albedo_table_mirrors_the_wesl` 守漂移），实时只做双线性插值。`diffuse_roughness == 0` 时 `Ê ≡ 1` ⇒ 补偿**精确为零**，Lambert 路径逐位不变。
   - **顺带发现规范 erratum（已数值验证）**：`ρ_ms` 的 LaTeX 写作 `(ρ²/π)·…`，但那个 `1/π` **与同段声明的"ρ→1 时 E_diffuse→1"自相矛盾**（按字面实现白炉只能到 0.70），且量纲不一致（`f_comp` 已带 `1/π`，`ρ_ms` 必须无量纲）。Prism 采用去掉该 `1/π` 的读法——这是唯一能让规范自身不变量成立的读法，推导写在 `eon_rho_ms` 的文档注释里。
   - **门禁当场暴露的两处能量偏差已在同轮修掉**（这就是它存在的意义）：① **金属基底过亮 11%**（1.11）——根因是多散射补偿消费的解析方向反照率是**视角无关**的（Karis `scale+bias` 只依赖粗糙度），而实际瓣随视角在 0.88–0.99 变化；改为消费**烘出来的真实 `E(µ,r)` 表**（仓库自己的 GGX VNDF 重要度采样 bake，非照抄参考路径），白炉回到 1.00。② **glossy-diffuse 耦合**（1.13 @ 掠射）——`1 − F(v·h)` 换成规范语义要求的 `1 − E_dielectric(ωo)`（镜面瓣的**方向反照率**），同样用烘表提供 `E_dielectric`（在参考介电常数上烘出、按 authored `F0` 线性缩放，`F0=0` 与默认两个端点精确）；白炉回到 1.00。

   **第七片（同轮）transmission 能量模型**：白炉门禁把 translucent base 加进来后测出 **3.74**，诊断出三处语义/能量错位并全部修掉：① `transmission_weight` 是 slab 的**统计混合权重**，原实现却把透射瓣**加**在反射基底上（改成 `base·(1−w) + w·translucent`）；② 透射项是 BRDF，原实现漏了 `1/π`（自身反照率成了 `(1−f)²·π ≈ 2.9`）；③ 只有透射、没有 slab 自身反射，掠射时界面该反射的能量被丢掉（0.74）。补上光滑双界面 slab 的闭式解 `T=(1−f_v)(1−f_l)/(1−f_v f_l)`、`R=f_l+(1−f_l)²f_v/(1−f_v f_l)`（**精确 `R+T=1`**）后回到 1.00。连带效果：slab 一旦能量封闭，`R+T` 就与波长无关，色散随之"看不见"——所以把色散改成走**逐通道折射路径长度**（`1/µᵗ`），这才是色散的物理机制，也让它在能量封闭后依然可见。

   **第十片（同轮）coat 能量闭合**：把 coat 叠加加进白炉门禁后，先测出 **0.72**。排查过程中**纠正了一次自己的误判**——0.72 里有一部分是**求积分辨率**（默认 `clearcoat_roughness = 0` 是近镜面瓣，均匀网格采不到，用粗糙 coat 复测即是 0.98–1.00），但剩下的 **±8% 视角相关误差是真实的模型缺陷**，且 768² 网格证明它收敛、不是测量噪声。
   - **缺陷**：我最初的做法是把 coat 瓣**乘**上 `r_slab / A`（`A` = 瓣反照率估计）——这个比值随光方向变化而瓣又给它加权，**积分后并不等于** `r_slab`（这正是 ±8% 的来源；两种估计量分别偏 2.3× 与 6%）。
   - **正确构造（精确闭合）**：加一个**零反照率的再分配项** `(r_slab − A)·(n·l/π)`——它的半球积分恰好是 `r_slab − A`，于是 `lobe + (r_slab − A)·(n·l/π)` 的方向反照率**精确等于 `r_slab`**，与估计量 `A` 的精度无关（`A` 只影响修正项的**形状**，不影响能量预算）。`A` 用**精确的 Schlick 分瓣反照率** `F0·E_white + (1−F0)·B`（`B` = 用 `(1−v·h)^5` 加权的瓣反照率，从仓库自己的 `integrate_dfg` 烘出，与 `E_white` 同源）。基底则拿闭式 slab 透射 `t_slab`；`t_slab + r_slab = 1` 精确成立。
   - **结果**：白炉含 coat 的配置 **grazing 0.984 / mid 1.001 / normal 1.002**，全部落在 1.00 ± 2% 内。顺带对齐了一个**语义**：coat 高光的 Fresnel 现在由 `coat_ior` 驱动（此前被钉在旧常量 `F0 = 0.04`）。
   - **覆盖**：白炉门禁现覆盖**全部三类 shading class**——principled（metal ×2 / 纯漫反射 ×2 / 带介电界面 ×2 / translucent / **coat**）、**Cloth（fuzz）**、**Subsurface**，全部 1.00 ± 2%。规范 §Testing 列出的配置已全部进门禁。

2. **扩展位段隔离（Bit-Region Isolation）**：`LobeMask` 开放枚举按**规范核心区 / Prism 扩展区**静态分段——OpenPBR 规范瓣占低位固定区段（随上游版本演进只增不改语义），NPR_FACE 与开放词汇表后续瓣占高位扩展区段。两区位段互不重叠，变长解包 (`prism_unpack_surface`) 按区段路由，杜绝"私有瓣污染规范语义"或"上游新字段撞车扩展位"。

   **已落地（code-truth）**：schema 现为**双密集段**——`KHR` 瓣占 slot `0..6`（emission/clearcoat/anisotropy/sheen/subsurface/transmission/**thin_film**），扩展瓣从 `EXTENSION_SLOT_BASE = 16` 起（NPR_FACE 从原来的 bit 6 **迁到 bit 16**）；`prism_material_schema` 的验证器**强制**这条规则（非双段布局直接 `NonContiguousRegistrySlots` 报错），所以"加规范瓣只会往低位段追加、加私有瓣只会往高位段追加"是**编译/校验期事实**而非约定。生成物 `SURFACE_LOBE_WORDS_BY_SLOT` 是按 slot 的 `[usize; 17]`（中段留 0），`LobeMask::all()` 相应改为"已定义位的 OR"。
3. **向下投影（Lossy Downgrade Projection）**：提供 `project_to_openpbr`——把含扩展瓣的 Prism über **有损投影**成纯 OpenPBR 参数块（丢弃 NPR_FACE/私有瓣、把私有效果近似并入最接近的规范瓣），用于导出到外部纯 OpenPBR/MaterialX 消费端。投影是"超集→基集"的单向收敛，须显式标注有损项，不保证视觉等价、只保证"是合法 OpenPBR"。

> **维护义务**：OpenPBR 是活标准（版本演进）。超集定位意味着 Prism 承担"跟随规范核心区"的义务——上游新增/修订字段须在规范核心区加法吸收并过合规门禁；私有扩展只能在扩展区演进，永不侵入核心区语义。

> **升级为能力基座**：§4.5 三约束不止约束“瓣”这一类扩展——应提升为**全管线能力/扩展点基座（PCM）的全局不变量**，统辖九类扩展点（瓣 / 参数通道 / 响应模式 / 传递重映射 / 缓存量 / 数据提供者 / 降级策略 / 作者节点 / 合成 pass），且 OpenPBR 核心瓣本身也自举为 `KHR` 命名空间的注册能力。详见 §5。

### 4.6 作者迭代闭环与可观测性/验证（易用 + 易维护的 AAA 落点）

> 对标 **UE5 Material Editor**（实时预览 + 指令/采样器统计 + 平台 stats）、**Frostbite** 材质验证与 FrameGraph 调试、**RenderDoc / PIX** 抓帧式着色调试、**Guerrilla Decima** 的置换/变体可视化工具、**id Tech** 材质热重载。取其“迭代快 + 可观测 + 可验证”，但全部做成**内建、确定、跨平台**（wgpu + WESL），不依赖外部抓帧，也不引入编辑器专用近似路径。

前文（§5–§14）把性能/易扩展打到次时代地基水准；AAA 材质系统的另一半竞争力在**迭代速度与可调试性**——本节把易用/易维护补到同一水准，且全部复用既有不变量（烘焙期单态化、pass 级 uniform 不进 permutation、双线对拍），不新增任何运行时成本。

**1. 热重载与即时预览（易用）**：manifest / MaterialX 节点图 / 受限 Rust 瓣改动触发**烘焙期增量重编**（仅改动材质，内容哈希命中则跳过，§8.4）；编译在途由“全瓣 über 回退 PSO”兜底着色（§8.4）——改参不黑屏、不卡顿，后台编完热切换。关键不变量：热重载走**同一条烘焙管线**，无“编辑器专用快速近似”分支，从结构上杜绝 editor-vs-runtime 漂移。

**2. 内建确定性调试视图（效果调试 + 易维护）**：一组只读旁路可视化，均为 **pass 级 uniform 切换、不进 permutation key**（§8.3），跨平台字节确定：
- **lobe_mask / 置换热图**：每像素实际特化的瓣集 + 所属 PSO + permutation 热度（定位“某材质悄悄炸出一堆变体”，§8.4）；
- **解耦着色缓存视图**（§14）：Resident / Stale / 未命中着色、生效 mip 层级、overshading 热图——把 §14 的缓存行为变成肉眼可见；
- **per-tile 分类/波前视图**（§8.3/§8.5）：Lit / Stylized / Custom 波前分布与 occupancy，直接看四线混排是否发散；
- **能量守恒残差热图**（§10）：furnace / 定向光对拍残差就地上色，哪里不守恒一目了然；
- **VT 缺页 / mip 回退视图**（§9）：缺页与降细节回退可视化。
相当于“内建的 RenderDoc/PIX”，但确定、跨平台、且随每个 PCM kind 自动获得（见第 5 点）。

**3. 验证门禁前移（shift-left，易维护）**：§4.5 合规对拍 / §10 furnace / §11 双线 twin / §8.4 cost 预算这些 CI 门禁，在作者**保存时即跑增量子集**（只测改动材质），把回归反馈从“提交后 CI”提前到“编辑器内即时标红”。manifest 的 `requires_caps` 在作者端即对**目标平台矩阵**做能力协商预检（§5.3）——弱平台不满足当场报错，而非上线才暴雷。

**4. 代价可观测（性能 + 易维护）**：每材质 / 每 permutation 的**静态代价**（瓣数、指令估计、采样器数、VT 页预算、cache-aux 字长）在作者端可见并入 `cost_hint` CI（§5.5/§8.4）——UE5 式指令计数，但确定且跨平台可枚举；预算超标在作者端即报，防某扩展悄悄变贵。

**5. 对扩展一视同仁（易扩展的乘数效应）**：以上热重载 / 调试视图 / 验证门禁 / 代价可观测**不为任何单一 kind 定制**——任何新注册的 PCM 能力（新瓣 / 新响应模式 / 新 provider……§5）凭其 manifest 的类型化 hook 与 schema（§17.5）**自动继承整套工具链**，无需逐 kind 手写编辑器/调试器支持。这是把 §5“单一真相源 + codegen”从运行时推广到工具链的红利：扩展越多，工具复用越划算。

> 五维度收益：**性能**=回退 PSO 零卡顿迭代 + 代价可观测防悄悄变贵；**效果**=furnace/对拍残差与缓存/波前行为就地可视化；**易用**=热重载 + 即时预览 + 当场合规/能力反馈；**易扩展**=新 kind 自动继承全套工具链（无逐 kind 手写）；**易维护**=单一烘焙管线无 editor/runtime 漂移 + 内建确定性调试取代外部抓帧。

---

## 5. PCM 能力基座：全管线能力/扩展点统一注册（“超集”的完整模型）

§4.4/§4.5 的"超集"目前只覆盖**一类**扩展——往 über 加瓣（`closure_mask` 的位）。但 §8.5 六步执行路径 + 作者层（§4）+ VT（§9）里，今天有**九种**各自为政、多数封闭的"扩展机制"，每种用不同的硬编码枚举/散落特判定界——与 §1 批判的"固定线硬顶 + 不固定线静默收口两套互不相干机制"同病。PCM 的升级：**把九类扩展点统一成同一套声明式能力契约，瓣只是其中一类**；全部烘焙期单态化消失，运行时仍是零分发的特化 WESL。

**九类扩展点（kind）× §8.5 落点 × 今天的封闭定界方式**：

| 扩展点 kind | §8.5 落点 | 今天怎么扩（封闭/散落） | 锚点 |
|---|---|---|---|
| **lobe 瓣** | 步骤3 瓣求值 | 改 `LobeMask` enum + `surface.rs` | surface.rs:153 |
| **channel 参数通道** | 步骤1 解包 | 手改 ABI header 动态段 | §17.1 |
| **response-mode 响应模式** | 步骤2 分类 + 步骤5 响应 | 改 `Illumination` **封闭四值枚举** | axis.rs:24 |
| **transfer 传递重映射** | 步骤5/6 | 无正式位置（塞 respond/custom） | §14.3 |
| **cache-aux 缓存量** | 步骤4 光照源 | `shade_cacheable_aux` 散在契约 | §14.3 |
| **provider 数据提供者** | 步骤1 输入 / §9 | 逐种硬写（SDF 图集/ramp LUT/测量页） | texture_streaming/* |
| **downgrade 降级策略** | 步骤1 降级 / §7 | 全局统一，扩展瓣无自定义钩子 | §7.2 |
| **author-node 作者节点** | §4 作者层 | 逐格式写映射 | §4 |
| **composite 合成 pass** | 步骤6 合成 | 描边等硬编进步骤6 | §8.5 步骤6 |

**九个点、九套定界 → 一个注册表**：`PRISM_lobe_face` 只是 `kind=lobe` 的一条 manifest；新增响应模式（`X_studio_mode_watercolor`）、动态通道（`PRISM_channel_wetness`）、描边 pass（`PRISM_pass_outline`）流程完全同构，走注册表而非改封闭 enum。超集（加瓣）由此降为 PCM 的一个 kind。

### 5.1 核心自举（dogfood）：消灭"核心 vs 扩展"特判
OpenPBR 的 base/specular/coat/... 本身也注册为 `kind=lobe` 能力，命名空间 `KHR`（规范核心）；NPR_FACE 为 `PRISM`，私有瓣为 `X_studio_`。代码里不再有"核心瓣硬编码、扩展瓣走注册"的二分——只有一个注册表，区别仅在**命名空间 + 稳定级 + 位区**（§4.5 位段隔离）。这是 Vulkan（core 由 EXT 晋升）与 USD（内置 schema 也只是 schema）的红利：**唯一真相源 + codegen**，把 §17.5 自描述 schema 升为**所有 kind 的 manifest 格式**，`surface.rs`↔WESL 手写漂移从结构上消失。§4.5 三约束自然成为 PCM 全局不变量（合规对拍 = 只用 `KHR` 项 → 响应等于 OpenPBR 参考，算术 ≤1 ULP（见开篇口径）；位区隔离 = 命名空间各占独立位/槽区、永不回收；向下投影 = 丢非 `KHR` 项投影回纯 OpenPBR）。

### 5.2 性能不变量：烘焙期单态化，不是运行时分发（对九类一视同仁）
PCM 的全部治理机器（命名空间解析、能力协商、used/required、位区分配）在**烘焙/加载期**求值完毕并蒸发；运行时只剩**已特化好的那一份 WESL**，零 dispatch、零解释、零注册表查询——这是与"插件 VM"划清界限的红线。严守 §8.5"permutation 边界只由步骤1/3 决定"：transfer/cache-aux/provider/downgrade/composite 全部编入烘焙期置换 key 或 pass 图，运行时无新增 PSO、不改分类 key。置换聚类按"扩展组合原型"做（§8.4）。
**已落地（P2-j 第一片，见 §13.a）**：类集**已经**是注册驱动——`ShadingClassTable::from_registry(PCM 注册表, lobe 目录)` 在管线构建期建表：先放专属子系统的 render-class 桶（`Water`/`Hair`，它们不看 illumination），再按**注册槽顺序**放 `Kind::ResponseMode` 的行（unlit/npr/custom，**类数来自注册表**），然后按『最具体优先』放 `Lit` 的闭包桶（`subsurface`/`clearcoat`/`cloth`，**只在该 lobe 被 schema 声明时存在**），最后是 default 行；闭包桶与 lobe 的绑定本身也由 schema 的 `closure` 字段生成 `SURFACE_LOBE_CLOSURES`，response-mode 的集合/顺序/槽位由 `[[response_mode]]` 生成 `SURFACE_RESPONSE_MODES`，shading 侧只把名字解析成自己的 `ClosureKind`/`Illumination`，未知名字在管线构建期**响亮报错**（P2-i 第三/第四类 kind，见 §13.a）。表里没有、注册表里有的 response-mode 会让建表**报错**（注册是声明，没有实现就必须在构建期响亮地失败，而不是把材质悄悄归到别的类）。热路径不变：`classify_material_header` 仍是零分配的特化实现，而它与表走的**穷举平价门禁**（is_active × render-class × illumination × 闭包位组合）保证两者永不漂移；WESL 的 `CLASS_*` 常量与表逐行对拍的平价门禁也已落地（闸门读**出货 WESL 源码**）。**类数与容量已分离（第二片）**：shader 侧 prefix-sum/scatter 的数组本来就是**定宽**的（WGSL 没有动态数组），所以 `MAX_SHADING_CLASSES` 保留为**容量**，而**实际派发的桶数**取自类表——`ShadingClassTable::class_count()`（= `max(id)+1`，并要求 id **致密铺满** `0..count`，因为 work plan 按 id 索引），构建期用 `validate(capacity)` 同时机检**致密性**与**容量**（放不下就是构建错误，而不是静默覆盖）；分类 pass 的 `class_count` 改为读**一次构建、缓存**的表。今天类数正好等于容量，所以行为逐位不变（`prism_render_scene --lib` 1602 全绿）。§8.5 波前 occupancy 不受影响：桶数、每个桶的求值分支与逐像素分类**一字未改**，变的只是『策略来源』（注册表 → 表 → pass 参数）。
> **唯一热路径结构改动——response-mode**：步骤 2 的 9-way 分类今天是定值（`material_classification.wesl`）；开放响应模式意味着**类数本身变成注册驱动**（prefix-sum/scatter 跑在"注册的 class 集"上）。它仍是**烘焙期确定的固定表**，非运行时动态分支——分类表在管线构建期生成。这是本升级唯一触碰热路径结构的点，须单独立项并验证不回归 §8.5 波前 occupancy。

> **地址空间是稀缺资源：摘要的"读写分离"（P1-h 深化，见 §13.a）**。上一段的红线有个必然推论：既然运行时只有**零分发**的一条路，那么一条 per-material 事实要在运行时可见，唯一的载体就是 header 里那 4 word 摘要——64 个槽位（4 命名空间 × 16）。给一个 **运行时永远不会读**的 kind 发一个槽，等于往热路径塞一份死状态，同时挤掉真正需要地址的扩展；Prism 区只有 16 槽，第一版目录（加满 22 行）就会把它吃干净，下一个本体扩展立刻 `PoolExhausted`。所以 `registry_slot` 的语义收紧为**"运行时读得到 = 才给地址"**：`Kind::header_resident()` 为真的 `lobe`/`channel`/`response_mode`/`cache_aux` 常驻摘要；`transfer`/`provider`/`downgrade`/`author_node`/`composite` 按本段开头那句"编入烘焙期置换 key 或 pass 图"**登记为 identity-only**（`uid` + kind + 命名空间 + 稳定级 + 能力需求照旧，能力协商按 `uid` 进行），只是没有槽。两个方向都由 `validate()` 机检（缺槽/多槽各自一个具名错误），所以"哪个 kind 占摘要"是可枚举、可 CI 守门的事实。代价与边界说清：这**不**放宽任何能力/晋升/位区隔离语义，只是把 64 槽花在有读者的地方；`author_node` 因 §4 前端未落地而无实例（kind 与 hook ABI 已就位，落地即进同一张表）。

### 5.3 能力协商（capability）：跨平台确定性降级
借 Vulkan feature/limit 模型。每条 manifest 声明 `requires_caps`（对象空间缓存 / VT / f16 / compute scatter 等），目标平台广播 caps，**烘焙/加载期**协商：`required` 不满足 → 烘焙/加载期**显式报错**（如 VK required ext），不留运行时惊喜；`used`（非 required）不满足 → **graceful ignore**（glTF 式），材质投影回不含此扩展的变体。弱平台由此从 §8.5"关缓存只走步骤4(b)"升级为**全管线能力感知的确定性降级**——一条材质在 Web/移动上特化成什么，是烘焙期可枚举、可 CI 的事实。

**已落地（P1-h 首批，见 §13.a）**：schema `[[lobe]]` 增 `requires_caps`，codegen 烘进 `LobeLayout`；`stability` 是 `required`/`optional` 的**唯一策略源**（`stable` ⇒ 存在即 required；`experimental` ⇒ graceful ignore），所以作者不需要、也不能自己填一个"我要 required"的字段；`GpuMaterialHeader` 加 4 word 摘要 `extensions_{used,required}_{low,high}`（§8.2），由 `lobe_mask` **派生**而非可写——header 永远不可能声称一个材质并不携带的扩展。协商本体在 `prism_material_pcm`（九类 kind 一张注册表），`prism_render_material::capability` 只做 schema→注册表的桥 + 摘要派生；`tests/pcm_parity.rs` 双向断言内置目录与 schema 派生表**逐行一致**（槽位 / `uid` / 命名空间 / 稳定级 / `requires_caps` / §17.2 能量策略——后者由 codegen 从字段级列轮转生成，非手抄）。今天没有任何瓣声明能力需求（全部 pure ALU + 标准绑定），所以机制由合成用例 + 平价门禁覆盖，而不是往真实表里塞假需求充数。

### 5.4 manifest 与 hook ABI（声明式、codeless）
每条扩展 = 一份 TOML manifest（codeless）。字段分**不可变身份**与**可变归属**两组，是本节相较早期草案的关键升级——命名空间不再是 `id` 的前缀，而是独立字段，晋升只翻字段、不改身份：

| 组 | 字段 | 可变性 | 语义 |
| --- | --- | --- | --- |
| **身份（永久钉死）** | `uid` | 不可变 | 全局唯一稳定标识（内容无关的分配号），一经发放永不改写，是所有交叉引用 / 依赖 / 位掩码的锚 |
| | `registry_slot` | 不可变 | 永久钉死的位 / 槽区，永不回收；与 `uid` 一一绑定。**HEADER 常驻形态**：运行时真会读该 kind（`lobe`/`channel`/`response_mode`/`cache_aux`）才有槽；烘焙/pass 期即蒸发的 kind（`transfer`/`provider`/`downgrade`/`author_node`/`composite`）登记为 **identity-only** 形态（无槽，见 §5.2），身份/归属/能力语义完全相同 |
| **归属（可晋升）** | `namespace` | 可变（枚举） | `KHR`（规范核心）/`EXT`（跨厂）/`PRISM`（本体私有）/`X_studio`（工作室私有） |
| | `vendor` | 可变 | 发布方标识（晋升 / 并厂时更新） |
| | `stability` | 可变 | 实验 / 候选 / 稳定级 |
| | `id` | **派生** | 由 `namespace` + 语义名规范化得到的展示名（如 `KHR_lobe_face`），仅供人读与 glTF / MaterialX 互操作，**不作身份锚** |
| **能力描述** | `kind` / `version` / `requires_caps` / `energy_policy` / `view_dependent` / `replaces_core` | — | 同前；`version` 独立于 OpenPBR 版本轴；完整 schema = §17.5 |

**晋升 = 翻字段，不是改名**：`X_studio → EXT → KHR` 只改 `namespace`/`vendor`/`stability` 三个可变字段，`uid` 与 `registry_slot`（位区）保持不变——因此晋升**不破坏任何交叉引用、不触碰已钉死的位掩码绑定**，根除了“晋升即重命名即全链路失效”的自相矛盾（早期把命名空间塞进 `id` 前缀会导致此问题）。`id` 作为派生展示名随 `namespace` 自动重算，供 glTF 风格互操作，不参与任何绑定。

**§4.5 三约束落为字段谓词**：命名空间升为字段后，§4.5 的全局不变量从“人工审读的约定”变成**可机检的字段谓词**——合规对拍（约束 1）= “凡 `namespace==KHR` 必与 OpenPBR 参考实现字节对拍一致”；位区隔离（约束 2）= 位分配以 `namespace` 为分区键静态控制；晋升闸门 = 一台只允许 `X_studio→EXT→KHR` 单向跃迁的字段状态机。CI 直接枚举字段即可守门，无需人工审读。

每类 kind 有类型化 hook 签名（lobe: unpack/classify/sample/respond；provider: produce_page；transfer: remap；composite: record 等）。受限 Rust 瓣（§5.4.1）编译期由 `proc-macro` 产出 WESL 孪生、CPU 金标准即作者原生 Rust → `golden="auto"`，任何 kind 自动获 twin 对拍（算术 ≤1 ULP，§11）；裸 WESL 为不安全逃生口（`golden="none"`、CI 标红、**仅烘焙期**，运行时永不加载任意 shader——安全边界）。ABI header 加 4 word 扩展摘要 `extensions_{used,required}_{low,high}`（§8.2）——`used`/`required` 各 32 位覆盖 64 个注册槽位；OpenPBR 核心位与 PCM 注册扩展位走双命名空间 / 双版本轴，结构性不撞车（根除 §15 一条风险）。

**已落地（P1-h 收官，见 §13.a）**：上句的 hook 表已是代码——`prism_material_pcm::hooks` 里 `Kind::hooks()` 给出九类 kind 各自的有序 hook 表，每个 hook 带 `Stage`（`Bake`/`Runtime`）与**由 stage 推导**的 `Twin` 义务（runtime ⇒ 必须过 §11 双线对拍；bake ⇒ 离线例外，无需孪生），`Kind::touches_class_table()` 则把 §5.2 那条唯一热路径改动收敛成谓词。manifest 侧补齐两件事：**归属/能力描述组**加 `energy_policy`（§17.2；`EnergyPolicy::roll_up` = `coupled > independent > none`，非 `lobe` kind 声明能量策略会被 `validate()` 拒绝），**身份组**则按 §5.2 分两种形态——运行时真会读的 kind（`lobe`/`channel`/`response_mode`/`cache_aux`）钉 `registry_slot`，烘焙/pass 期就能蒸发掉的 kind（`transfer`/`provider`/`downgrade`/`author_node`/`composite`）登记为 **identity-only**（无槽，仍进同一张表、同样晋升与协商，协商按 `uid` 走 `required_caps_of_uids`）。理由见 §5.2：64 槽摘要是唯一零分发的 per-material 地址空间，给没有读者的 kind 发地址就是往热路径塞死状态。

#### 5.4.1 行为作者模型：节点图组合 → 受限 Rust 瓣 → 裸 WESL（取代"受限 DSL"）

早期草案把自定义行为寄托于一门"受限 DSL"。本版**取消自造 DSL**：DSL 唯一买到的东西是"单源 → CPU/WESL 字节一致"，而**布局**一致已由 §17.5 schema 从结构上保证，只剩**行为数学**需要单源。与其发明一门新语言，不如直接用团队本就在用的 Rust。行为作者按"由易到难、由封闭到开放"分三档：

| 档 | 作者写什么 | 覆盖面 | 新金标准/孪生 | 落点 |
|---|---|---|---|---|
| **① 节点图组合** | 在节点图里连接**已验证的瓣/原语**（数据，非代码） | ~95%，OpenPBR 超集 | 不需要（组合是确定性降级，只验证降级器一次） | §4 作者层 / §6 烘焙 |
| **② 受限 Rust 瓣** | 用**受限 Rust 子集**写新瓣行为数学，`proc-macro → WESL` | 需要新数学的长尾 | 需要（仅这一个瓣一次性） | 本节 hook |
| **③ 裸 WESL 逃生口** | 直接手写 WESL + 手写 CPU 金标准 | 极端 / 临时 | 手写双份，`golden="none"` CI 标红 | §11 |

**为什么是 Rust 而非另一门 DSL**：CPU 金标准 `prism_render_shading` 本就是原生 Rust。让 ② 的作者直接写 Rust，则**金标准侧零转译**——真值就是作者亲手写的那份 Rust，最可信；**只有 GPU 侧的 WESL 孪生是生成物**。这比"WESL 子集 → 转译回 CPU"安全（后者让"真值"本身成了生成产物）。先例：CubeCL（Rust→WGSL）、rust-gpu（Rust→SPIR-V）。

**② 是"受检子集"，不是任意 Rust**：为可转译 WESL + 可字节对拍，② 禁止 heap / `dyn trait` / 递归 / 无界循环，`proc-macro` 必须**拒绝并报错**而非静默降级。浮点字节确定性（sin/cos/exp/FMA/舍入/fast-math）是语言无关的硬问题，两侧共用一个 `no_std` 软件数学库消解。

**离线 author-node 例外**：只在烘焙期跑、永不进 GPU 运行时的扩展点（§5 的 author-node / provider / transfer 烘焙类）无需 WESL 孪生，可放开到近乎完整 Rust；但凡进金标准 crate 的部分仍须过同一确定性数学库闸，以免污染真值。

> 边界：节点图（①）是**组合层**，发明不出新闭式瓣；真正的新数学必然下沉到 ②/③。① 覆盖绝大多数作者，②/③ 只服务长尾；`golden="auto"` 适用于 ②（同源生成 WESL），`golden="none"` 适用于 ③。节点图须为**受类型约束的图**（端口带类型、连接受限），且烘焙期做**规范化线性化**（拓扑序确定、浮点求和顺序稳定），否则作者可连出违反 §3.5 四线正交 / 导致瓣坍塌的结构，或引入 CPU/GPU 浮点顺序漂移。

#### 5.4.2 编辑器渲染插件与"打包即烘焙"（双运行时 · 同源 WESL · 信任边界）

②/③ 的作者产物如何进引擎？**不是运行时插件 VM（§5.2 红线），而是编辑器期加载、打包期烘焙**。关键是分清**两个运行时**：

| | 编辑器运行时（开发期） | 出货运行时（打包后） |
|---|---|---|
| 渲染插件 | **可动态加载 / 热重载** | 不存在插件 |
| dispatch | 允许动态（图快速迭代） | 零 dispatch（§5.2/§8.5） |
| 着色来源 | 插件提供的 WESL **动态组装 / 编译** | 烘焙出的静态单态化特化 |
| 字节确定性 | 预览可放宽 | 必须双线一致（§11） |

**打包 = 烘焙**：出货打包这一步**就是**单态化——把编辑器里动态用到的瓣冻结成静态 WESL + 零 dispatch 的每材质特化，进最终构建；**插件本身不随出货**，只有其烘焙产物进包。

**唯一真正的难点 = WYSIWYG 同源**：编辑器动态预览与打包烘焙**必须同源于一份 WESL**，只是两种编译策略（编辑器动态编译 / 打包静态单态化）。预览**绝不能走插件自带的 native 旁路**，否则作者所见 ≠ 出货所得。这与 §4.6"热重载走同一条烘焙管线、无编辑器专用近似分支"是同一条不变量，此处把它推广到**第三方渲染插件**。

**门禁落在打包口，不在预览**：凡会被烘进出货的 ②/③ 产物，必须过 CPU 金标准 + WESL 孪生 + 确定性数学库闸 + §11 字节对拍；编辑器预览可不要求字节确定（它只是预览）。好处：确定性高门槛只压在打包这一刻，开发期迭代可以快。

**插件边界 = 信任边界**：原生渲染插件是把本地代码灌进编辑器且最终喂给金标准 crate（真值）。第三方插件须**签名受信**或 **wasm 沙箱**，且其原语须过确定性闸 + CI 字节对拍后方可启用——否则污染的是全链路真值，比运行时出错更难查。

> 优先级：**中（易用 / 易扩展杠杆，P2+）**。① 节点图组合 + ② 受限 Rust 瓣的 CI 字节对拍是地基（随 §5 PCM 落地）；编辑器渲染插件 + 打包即烘焙是其**分发形态**，在第三方作者需求出现时再落。它不新增运行时架构，只新增"可加载的 PCM 包格式 + loader + 信任 / 沙箱策略"。

### 5.5 五维度小结
- **性能**：运行时零分发；成本全在烘焙期，archetype 置换聚类 + 内容哈希去重吸收（§8.4）；`cost_hint` 进 CI 防某扩展悄悄变贵。
- **效果**：NPR_FACE 升为 `PRISM_lobe_face@2`（SDF 图集 provider + 方向场）；glint/薄膜/测量 BRDF/水彩描边各作对应 kind 落地，均进 §10/§11 门禁，效果不设天花板。
- **易用**：三级作者入口（archetype → MaterialX 节点图 → 受限 Rust 瓣，§5.4.1；裸 WESL 为逃生口）；`required` 不满足给可诊断报错；MaterialX 往返（§17.6）对未知扩展优雅降级。
- **易扩展**：新增任何一类能力 = 写一条 manifest，不碰封闭 enum；晋升路径 `X_studio_ → EXT_ → KHR_`（thin_film 可作首个走完晋升路径样例）。
- **易维护**：单一真相源 + codegen 杀漂移；两条版本轴（OpenPBR 规范轴 / PCM 扩展轴）显式分离；合规门禁自动枚举 `KHR` 字段。

> 优先级：**高（架构杠杆）**。把 §4.4/§4.5 的"超集"从"能加瓣"升级为"整条管线被同一套治理扩展"。唯一硬骨头是 §5.2 的 response-mode 分类注册化（动热路径，单独立项，见 §13 P2-j）；其余八类严守烘焙期单态化、运行时零新增。诚实代价：需为六步执行模型 + 作者层 + VT 各定义稳定 hook ABI，前期设计量明显更大。

---

## 6. 烘焙层：分层 → 开放 über（一条线的落点，无 N 层硬顶）

本节只定义参数空间层栈及其 OpenPBR 单块产物。锈蚀、灰尘等可选择参数插值；不可归约的有序光学层走 §17.7，不能用本节替代：

### 6.1 分层解析为纹理空间混合（任意层数）
- 层栈（**任意层数，无 MAX_LAYER**）在烘焙期按遮罩**逐纹素混合**：
  `p_texel = Σ mask_i · p_i / Σ mask_i`。
- 关键：纹理空间混合天然"归一"——不管多少层参与，一个纹素产出**一组** über 参数。层数不限不会增加运行时代价,也不需要人为封 N 层。
- 混合的是**同一套 über 参数**（base_color/metallic/roughness/…）。参数插值不等价于非线性 BSDF 的面积加权，也不能代替多个界面的光学传输。
- 瓣存在性（如某层有 coat、某层没有）通过遮罩加权后决定该纹素的 `lobe_mask`：有能量的瓣进 mask，驱动静态置换。

**已落地（P1-c part 2，`pkg/prism_render_material/src/bake.rs`）**：`bake_layer_stack` + `LayerStack`（`bake_texel` / `bake_page`）把上式做实，并把"归一"的口径钉成三条可测规则：

1. **权重**：`w_i = coverage_i × mask_i(纹素)`，统一过 `sanitize_weight`（非有限 / 非正 ⇒ 0，即该层在该纹素不存在）。
2. **逐瓣归一（不是全局归一）**：核心字段在所有有贡献的层上归一；每个**可选瓣**只在**声明了它的**层上归一。于是"某层没有 coat"绝不会把 coat 的**形状**参数（`coat_ior` / `coat_roughness` / `coat_color`…）往中性默认拖——半覆盖的 coat 仍是 `ior 1.9 / roughness 0.4` 的 coat，只是 `coat_weight` 减半。这既是上式在"瓣拥有的参数"上的字面读法，也是唯一物理上讲得通的读法（把 `coat_ior` 当能量去插值没有意义）。
3. **存在性 = 并集**：瓣位在"存在某正权重层声明它"时置位，`to_full()` 据此丢弃缺席瓣的值（缺席瓣**永不**进 `pack()`，故不影响 ABI）。唯一的值派生例外是 `ANISOTROPY`：与单层路径 `MaterialRecord::lobe_mask` **同一条规则**——混合后 `anisotropy` / `anisotropy_rotation` 全为 0 则清位（一个叠到各向同性的层栈不该白白背一个各向异性置换）。

**单层恒等（烘焙不发明任何一位）**：`bake_layer_stack(&[layer], &[1.0]) == (layer, layer.lobe_mask)`——**逐位**相等，连"死瓣"（位为 0、`pack`/`to_full` 都不看、但 `from_full` 刻意原样保留以便检视的字段）与填充 word 都一致。由此**块的字节与"是否经过烘焙"无关**，材质块可安全哈希 / 去重，烘焙路径与直接路径可互换（门禁用真实 `MaterialRecord` 断言到 `pack()` 字节）。
**未覆盖纹素**（所有 `w_i == 0`）烘成**中性面**（`SurfaceParameterBlock::default`：规范默认参数 + 空 mask），不是残留或半混的块。
**页级产出**：`bake_page` 逐纹素回吐块，并返回 `PageBake { mask, uniform, uncovered_texels }`——`mask` 是页内**并集**（= 材质静态特化 key，任一纹素的瓣都不会被丢），`uniform` 说明是否真的逐纹素一致，`uncovered_texels` 是"未上色 UV 区"的作者侧信号。
**成本**：`f64` 累加 + 调用方持有的 scratch，逐纹素**零分配**；`f64` 求和让深层栈精确（相对误差远低于 `f32` 分辨率，`n` 层同值的均值原值回绕），且给定层序后**逐位确定**（可缓存 / 可哈希）。
### 6.2 产出：开放 über 参数块
- 规范化产物是**一个变长 OpenPBR über 参数块**（扩展现 `SurfaceParameterBlock` 变长打包为 OpenPBR 全字段 lobe，§4.4）+ `lobe_mask` + VT 页引用。瓣集按材质实际声明，**不受固定 7 瓣上限约束**；OpenPBR 的 base/specular/coat/fuzz/subsurface/transmission/emission/thin_film 各组按需进 mask。
- 没有 `lod_ladder`、没有 `TierPlan`、没有 `SlabOp`、没有 `MAX_*` 封顶。
- 单块产物不以闭包层数限制表达；光学图与专用程序另走 §17.7 的资源和成本准入。

```rust
// ir.rs —— 运行时无闭包图；烘焙产物是单一开放 über
pub struct BakedMaterial {
    pub surface: SurfaceParameterBlock, // 变长 über 参数块（瓣集按声明，无固定上限）
    pub lobe_mask: LobeMask,            // 开放位掩码，驱动静态特征置换（无损）
    pub features: MaterialFeatureFlags,
    pub render_class: MaterialRenderClass,
    pub illumination: Illumination,
    pub vt_pages: Vec<VtPageRef>,       // 取代固定 8 纹理槽，数量不限
    pub specialization: SpecializationId, // 含 lobe_mask，不含 tier、不含全局 MAX
}
```

### 6.3 作者节点图去哪了
MaterialX/OpenPBR 的程序化节点（noise/curve/blend）在烘焙期**烘到纹理**（VT 页）或**固化成常量参数**。运行时只采样纹理 + 跑静态特化的 über，不解释图。这正是 Frostbite/UE 的实际做法。

---

## 7. 降级：改输入不改模型（取代塌缩与 per-pixel 裁剪）

每材质跑编译期特化的瓣集，瓣数/特征在距离上**恒定**。默认质量缩放改变输入细节和采样精度，不改材质拓扑；复杂光学程序的目标近似和替代规则见 §17.7。

### 7.1 距离 LOD = 纹理预过滤（自动、不改拓扑）
- VT mip 链自动降细节；带宽随距离下降，着色瓣数不变。
- **高光抗锯齿**（Toksvig / LEAN）：把 mip 下采样丢失的法线细节转成等效 roughness 增量，远处高光不闪烁。
  `α_eff² = α² + 2·σ_normal²`（σ 由法线 mip 的方差估计）。
- 这替代了塌缩里"法线聚合"的角色，但不改模型、不改瓣数。

**已落地（P1-a 第一片：解析式逐像素纹理 LOD，见 §13.a）**：上面的"带宽随距离下降"在运行层曾有个硬缺口——材质 resolve 是**计算 dispatch**，没有 `dpdx/dpdy`，于是所有材质贴图都用 `textureSampleLevel(..., 0.0)` 采样：任何距离都是满带宽 + 满走样，正好与 §7.1 相反。补法不是"估一个 LOD"，而是**解析求**：resolve 本来就有三角形的三个顶点（位置 + UV）与本帧的 `clip_from_world`，把它们投影到屏幕即可得到屏幕空间三角形，重心坐标在三角形上仿射，所以它的梯度是常量——由 2×2 屏幕边矩阵求逆直接得到精确的 `dUV/dx` / `dUV/dy`，再按标准 GPU 规则 `lod = log2(max(‖dUV/dx·dims‖, ‖dUV/dy·dims‖))` 取级（**按每张贴图自己的尺寸**，所以同一材质上的 256² 查询表和 4K 反照率各自走各自的 mip）。CPU 金标准 `prism_render_shading::texture_lod` 与 WESL 孪生 `material_sample.wesl::prism_uv_gradients` / `prism_texture_lod` 逐式同序，并由**真机 GPU 对拍门禁**（`prism_render_material_gpu/tests/texture_lod_gpu_parity.rs`，直接从 `material_sample.wesl` 抽源码编译）覆盖缩放 / 旋转 / 剪切 / 非方形贴图 / 退化三角形 / 非有限输入。

两点是实测踩出来的，写进代码注释：① **退化三角形**（|det| ≤ 1e-6 px²）与**顶点在眼后**都回落到 mip 0——这正是补丁之前的行为，所以这个改动只可能消除走样/带宽，不可能改变一个正常表面的材质；② 非有限输入必须用**范围比较**（`x > -1e37 && x < 1e37`）而不是 `(x - x) == 0` 这类有限性惯用法——Metal 的 fast-math 会把后者折成常量，实测导致无限 UV 采样出无限 LOD（真机对拍抓到并钉死）。

### 7.2 性能 LOD = 静态置换 + 采样缩放（无损 / 可控）
- **静态特征置换**：按 `lobe_mask` 编译期裁掉用不到的瓣（没有 clearcoat 的材质不编 clearcoat 分支）。这是"界"的真正所在——每材质编译成它的确切瓣集，无损,确定。
- **贵瓣采样缩放**：SSS/透射/多次散射的**采样数**按画质档缩放（如 SSS 卷积半径采样 16→8→4）。模型不变,只是数值精度降,平滑可控,不跳变。
- **per-tile 分类**（已有 9-way）：保证波前一致,降低分支代价。
- 注意：这里**没有** per-pixel 动态砍瓣——瓣集在编译期就定了，运行时不赌预算。

### 7.3 为什么这比塌缩 / per-pixel 裁剪都好（对比）

| 维度 | 塌缩阶梯（否决） | per-pixel 预算裁剪（否决） | 本方案（静态特化 + 改输入） |
|---|---|---|---|
| 外观一致性 | 异构瓣合并有损，掠射角走样 | 砍瓣阈值附近跳变 | 同一模型，始终物理一致 |
| 档位过渡 | 两个模型间跳变 | 像素间不连续 | mip 连续 + 采样数平滑，无跳变 |
| 可预期性 | 塌缩结果对美术是黑盒 | 逐像素预算不可控 | 远处=模糊版自己，直觉可预期 |
| 跨平台确定性 | 需能量守恒塌缩算子 | 弱平台预算抖动 | 每材质代价编译期常量 |
| 硬顶 | 需固定档位数 | 需 per-pixel 预算上限 | **无全局硬顶，界=编译期特化** |
| 实现复杂度 | 塌缩算子 + CPU/WESL 双实现 | 动态调度 + 噪点 | 复用 VT + 高光抗锯齿 + 采样缩放 |

---

## 8. 运行层 ABI v6（破坏性，不保留 v4，无硬顶）

> **实现状态注记（2026-11-10）**：当前 `MATERIAL_ABI_VERSION = 6`。8-word 材质纹理行携带 `texture_id + width/height + page_size + generation`；source snapshot、visibility feedback、bounded page producer、双 slice completion-gated publication、material group page-table/atlas 绑定及 shader VT hit/coarse-mip/direct/default fallback 均已有实现。bootstrap/residency 按已发布材质实际引用集合裁剪；publication completion 后同帧重新发布受影响 material rows，确保 row 与 active VT revision 一起可见。portable non-bindless producer 现在接受所有单层 `MaterialVtFormat` 与非默认 source page geometry，选择完整 authored mip 并归一化为 RGBA8 portable tile；多层、无完整 authored mip 或非法 source 仍 fail-closed。仍未闭合：默认主 render pass 全链图像级 parity、跨适配器门禁及 direct per-material authored binding 路径。旧提案中的 `vt_page_offset/count` 不是当前 ABI 字段。

### 8.1 SpecializationId（去掉 tier，纯正交轴 + 开放 lobe_mask）
```
bits  0..8   illumination
bits  8..40  closure_mask (= lobe_mask 投影，驱动静态置换；位宽留足，支持开放瓣集扩展)
bits 40..48  render_class
bits 48..64  reserved（不放 tier；降级不产生新 permutation）
```
降级不改 permutation：同一材质在近景/远景用**同一个** PSO，只是采样的 VT mip 和采样数不同。瓣集扩展时在 `closure_mask` 位域内扩展，不改轴布局。

### 8.2 GpuMaterialHeader v6（目标布局）
相对 v4 的破坏性改动：
- 保留单一 `parameter_offset` / `parameter_size`，但其长度**由瓣集决定、变长**（不是固定 7 瓣，也不是 tier 数组）。
- `lobe_mask` 保留并作为**开放位掩码**，驱动变长解包 + 静态置换。
- **参数块布局 = OpenPBR Surface 瓣序**：核心 base/specular/geometry 常驻，可选瓣（coat/fuzz/subsurface/transmission/emission/thin_film）按 mask 低位优先顺序变长排布；WESL `prism_unpack_surface` 已是低位优先 mask 驱动聚集，补瓣只是加长每瓣字段数（§4.4），解包循环不变。
- NPR_FACE（NPR 私有瓣）在 OpenPBR 物理瓣之后排布，由 `Illumination::Stylized` 消费（§3.5）；`custom_program` 字段承接自定义线（§3.5）。
- 纹理段 `texture_offset/texture_count` → **VT 页引用**（指向 `texture_streaming` 的页表句柄），不再是固定 8 槽索引，数量不限。
- 删除一切 `MAX_*` 常量语义（`MAX_MATERIAL_TEXTURES` / `MAX_CLOSURE_SLAB_DEPTH`）。
- **PCM 扩展摘要（4 word，P1-h）**：`extensions_used_low/high` + `extensions_required_low/high`，由 `lobe_mask` 按 namespace/stability 派生（§5.3），覆盖 64 个注册槽位（19 word 基础字段 + 4 word 摘要 = **92 B**，WESL 各 `MaterialHeader` 镜像逐字段同步）。
- `MATERIAL_ABI_VERSION = 6`（schema `abi_version` 亦为 6；当前版本为材质纹理行增加 VT 元数据。Surface encode 已绑定 texture rows 与 VT page table/config/atlas 并写出 sampled material planes；GI evaluator 也有对应 rows/VT bind group 与 sampling 代码，但 Native composite group 2 不直接绑定这些资源，完整主帧消费仍未闭合）。
- `material_classification.wesl` 的 `MaterialHeader` 镜像同步更新字段名（现仍是 v4 布局：`parameter_offset/parameter_size/lobe_mask`）。

### 8.3 per-tile 分类（复用现有，不加 tier 维度）
- `classify_count → prefix_classes → scatter_work`（`material_classification.wesl`）保持 9-way，不扩成 9×tier。
- 质量档（采样缩放）作为 pass 级 uniform,不进分类 key——避免桶数爆炸。
- 波前一致性由 9-way 分类保证；分支代价由静态置换（lobe_mask）压低。

### 8.4 置换治理（无界的代价：permutation 爆炸的缓解）
"每材质静态特化"的真实成本是 shader permutation 数量。治理手段：
- **置换 key = 瓣集（lobe_mask）+ 特征 flags**，内容哈希去重；相同瓣集的材质共享 PSO。
- **archetype 聚类**：模板把常见瓣集组合收敛成少量热门 permutation，长尾稀少。
- **按需异步编译 + über 回退**：冷 permutation 未编译完时，临时用一个"全瓣 über"PSO 兜底着色（略贵但正确），后台编译完成后切换。保证不卡顿、不丢画面。
- **置换缓存**：以内容哈希为键落盘，跨进程/跨机复用（CI 预热）。
- 这样"无界"落在作者/模型层，permutation 数量落在可治理的工程层——而不是用一个全局 MAX 去粗暴封顶。

**已落地（P1-d 运行时）**：`prism_render_app::PipelineCache` 现是 ready/pending/waiting/canceled 状态机，`PipelineCompiler` worker 在后台编译精确 PSO，冷请求绑定 `full_lobe_fallback` 的全瓣 über PSO 后继续绘制；`MAX_IN_FLIGHT_COMPILES` 对描述符 backlog 做有界背压，每帧 `pump_pipeline_compiles` 把完成项切换成 `Ready`。`PipelineCache::prewarm` / `MeshPipelineSpecializer::prewarm` 已提供热门置换批量预热 API；§4.2 编辑器模板落地后直接喂 hot key 集合。

### 8.5 运行层统一执行模型（一条执行路径，四线共用，光照来源可切换）

关键定调：**运行层只有一条执行路径**。四线（PBR/NPR/混合/自定义）的差异只落在"采样期响应函数"（步骤 5），缓存命中与否只改"光照来源"（步骤 4），降级只改"输入纹理 mip/采样数"——这三者**都不新增 PSO、不改分类 key、不产生并行着色栈**。这是把 §3.5（四线正交）、§8.3（分类）、§14（解耦着色）、§7（降级）收敛成单一执行契约的落点。

```
1 解包    prism_unpack_surface(words, lobe_mask) → Surface（变长 OpenPBR 瓣集，低位优先聚集，§4.4/§8.2）
2 分类    per-tile 9-way（按 illumination/render_class 分波前）；质量档/预算 = pass uniform，不进 key（§8.3）
3 瓣求值  热=spec-constant 置换（编译掉未用瓣，无损）⇔ 冷=全瓣 über + mask 瓣循环兜底（二者等价，§8.4）
4 光照源  (a) 对象空间缓存命中 → 读"传递无关入射辐照度"IncomingRadiance（§14.3）
          (b) 未命中/首触/视角相关 → 屏幕空间直接积分（§8 über 回退，非并行栈）
          两源归一为同一 IncomingRadiance 结构 → 下游响应函数无感（唯一分支点，不改 permutation/key）
5 响应    respond()：PBR 乘 albedo·评估 BRDF ｜ NPR 施 ramp(+fwidth 解析 AA) ｜ 混合按 illumination 遮罩 ｜ 自定义走契约（§3.5/§14.3）
6 合成    + 视角相关项（GGX/coat 高光、描边）→ 输出；主 pass TAA
```

- **一条路径的意义**：弱平台 / 关闭缓存 = 只走步骤 4(b) 的屏幕空间源，其余步骤完全不变——缓存只是把步骤 4 的来源从"逐帧屏幕积分"换成"对象空间复用"。没有第二套着色栈，不保留旧着色 API（破坏性）。
- **四线正交落在步骤 5**：步骤 1/2/3/4 四线完全共用，差异只在 `respond()` 内部的响应函数（§3.5）；缓存层对四线中立（§14.3），这是 PBR/NPR 精度能一致的结构根因。
- **permutation 边界只由步骤 1/3 决定**：key = 瓣集（lobe_mask）+ 特征 flags；步骤 2 的质量档、步骤 4 的缓存命中、步骤 6 的降级都**不参与 key** —— permutation 数量与"降级 / 缓存状态 / 画质档"彻底解耦（§8.3/§8.4）。
- **波前一致性**：步骤 2 的 9-way 分类把 Lit/Stylized/Custom 分到不同波前，步骤 3 的静态置换压低瓣分支，步骤 4 的两源归一避免"命中/未命中"在波前内分叉成本——三者叠加保证四线混排场景下的 occupancy。
- **响应模式开放化的热路径代价（§5.2）**：若把步骤 2 的 9-way 分类从定值升级为“注册驱动的响应模式集”（PCM response-mode kind），类数变成**烘焙期确定的固定表**（非运行时动态分支）——这是全管线扩展里唯一触碰热路径结构的点，须单独立项并验证不回归本节波前 occupancy。

---

## 9. 纹理：虚拟纹理（距离 LOD 的载体，复用现有地基，无槽上限）

现成基础设施（无需从零造）：
- `texture_streaming/indirection.rs`：GPU 页表，每项 `PAGE_TABLE_ENTRY_WORDS=4` 词，二分可查，CPU `lookup` 与 shader 二分同序。
- `texture_streaming/residency.rs`：`NotResident→Requested→Resident` 状态机 + 优先级 + 字节成本。
- `feedback.rs / scheduler.rs / pool.rs`：反馈优先级 + 预算调度 + 物理页池。

重构动作：
- 删除 `MAX_MATERIAL_TEXTURES = 8` 的语义约束，材质引用**任意多** VT 页，不占固定槽。
- **距离 LOD 完全交给 VT mip**：远→采样高 mip，页更小、带宽更低，着色模型不变（§7.1）。
- VT 缺页（`Requested` 未到 `Resident`）时采样回退到已驻留的更高 mip——降细节而非卡顿，仍是同一模型。

---

## 10. 效果：必补的物理项（进 CI 门禁）

- **多散射 GGX 能量补偿**（Turquin / Kulla-Conty）：修正单散射 GGX 高 roughness 丢能量。查表 `E(μ,α)`、`E_avg(α)`，补偿项
  `f_ms = (1-E(μ_o))(1-E(μ_i)) / (π(1-E_avg))`，乘以 `F_avg` 的多次反射级数。
- **Furnace test（白炉）CI 门禁**：均匀环境光下验证反照率守恒。CPU 金标准 + WESL twin 都跑。
- **高光抗锯齿**（Toksvig/LEAN，§7.1）：远处高光不闪烁；这是距离 LOD 的无损手段。
- **原理化分层 BSDF（coat/base 能量耦合，非瓣求和）**（§17.2）：coat 对其下 base 的能量不是简单叠加，而是按 Fresnel 透射做能量预算耦合（coat 反射掉的能量不再喂给 base），并统一 coat 吸收/变暗（`coat_darkening`）。取代"各瓣独立求和"的能量不自洽；进 furnace 门禁与双线对拍。
- **NPR**（`Illumination::Stylized`，§3.5）：ramp 量化 / SDF 面部阴影（Prism 私有 NPR_FACE 瓣，OpenPBR 之外）/ 描边，作为对**同一 OpenPBR über 输入**的正交非物理响应；不进物理 furnace 门禁，但进 ramp/描边视觉回归。
- **thin_film 虹彩（OpenPBR thin_film 瓣，开放瓣首个落地示例）**：薄膜干涉随 `thin_film_thickness` / `thin_film_ior` 产生彩虹色高光（肥皂泡、氧化金属、涂层）。按 OpenPBR 作为新 lobe 加入开放词汇表——新增 `LobeMask::THIN_FILM` 位 + 3-word 块，`prism_unpack_surface` 低位优先循环自动容纳，老材质 mask 不含该位、零影响。这是"新物理项 = 加法补瓣"路径的验证用例（§4.4）。
- **OpenPBR 字段已全部补齐**（§13.a）：base 组（`base_weight` / `base_diffuse_roughness`）、specular 组（`specular_weight` / `specular_color` / `specular_ior`，取代 `reflectance` / `specular_roughness_anisotropy`）、coat 全 6 项、fuzz 全 3 项、subsurface 全 5 项、transmission 全 7 项、emission 2 项、thin_film 3 项、geometry 全 6 项，全部以加法扩字段方式落地，各带 furnace / 对拍门禁。**白炉能量不变量**（规范 §Testing 的 7 个配置）已到 1.00 ± 2%。
- **开放瓣扩展机制**：任何新物理项（如各向异性 SSS）走同一路径——新位 + 变长字段 + 静态置换，不冲击现有材质、不加全局硬顶。
- **glint 离散闪烁瓣（Prism 私有，开放瓣第二个落地示例）**：车漆金属片/雪/沙/闪粉这类表面在一个像素足印里只有**有限个**镜面小片，高光是稀疏、随视角与光照瞬时对齐而闪的，连续 GGX 表达不出来。已作为一等 ABI 瓣落地（schema 第 17 槽、4 word 块、`PRISM` 命名空间）并接进 über 高光：估计量是**计数式**的（`k ~ Poisson(N·D·dω)`，`D_glint = k/(N·dω)`），**期望等于光滑 NDF**，所以它是"重塑高光形状"而不是"加一份能量"，`glint_weight` 属于耦合能量预算而非独立瓣。

---

## 11. 双线确定性（保留，这是优势）

- CPU 金标准（`prism_render_shading`）+ WESL GPU twin 双线对拍（算术 ≤1 ULP），重构中保留并扩展覆盖：
  - über BSDF、多散射补偿、高光抗锯齿、VT 页寻址（`indirection::lookup` 已 CPU/shader 同序）、烘焙期分层混合、变长解包，均 CPU/WESL 双实现对拍。
  - furnace / 能量守恒 / VT 寻址一致性作为回归门禁。
- 注意：这与旧文档"两套并行物理栈"无关——物理侧已收敛（`prism_render_architecture` 依赖 `prism_physics_core`，cloth 为薄 façade）。

- **Material-VT GPU ABI 门禁（2026-10-13）**：`prism_render_scene` 新增真实设备测试
  `gpu_material_vt_page_table_words_match_shader_binary_search`，并新增
  `material_vt_gpu_parity` 集成门禁。测试把实际 page-table/config/atlas 资源绑定到
  shipping `material_sample.wesl` 消费者，在 GPU 上覆盖命中、粗 mip 回退、直接纹理回退、
  generation 失配、越界索引与 completion/reclaim 契约。默认没有真实 adapter 时安全跳过；
  设置 `PRISM_REQUIRE_GPU=1` 才将 adapter/device/能力不满足升级为失败，用于有真实 GPU 的
  发布验证。它验证的是 Material-VT ABI、消费者与生命周期契约，**不等价于该测试本身证明**
  主 render pass、residency producer 或完整 atlas 生产链路的端到端硬件门禁；Material-VT
  页表消费已在 `shading_resolve` 接线。独立 P3 shade-cache 的 atlas/page-table consumer
  也已接入 group 8；当前未闭合的是 shade jobs 到 active page store 的生产 publication
  生命周期，以及默认主 render pass 的端到端硬件 readback/parity。

- **当前工作树的 Material-VT 接线证据（2026-10-13）**：已提交的
  `07cd064cc` 接入材质主 bind group 的 VT 资源绑定，`a51547db6` 接入
  `Image` source snapshot/registry 生命周期，`5f2adee86` 增加 shipping
  `material_sample.wesl` 的真实 wgpu dispatch/readback parity gate。当前工作树还包含
  未提交的 `pkg/prism_render_scene/src/material/vt_producer.rs` 及相关接线：它按稳定
  source identity 做受限的确定性全源 residency，构造 page table/atlas staging，执行
  `RenderQueue` 写入并以 completion proof 发布。当前未提交接线还提供了
  `MaterialVtDemandRegistry` 和 typed UV/derivative demand aggregation，并在有真实
  demand 时接入 shared cross-frame streamer 的 debounce、priority、budget、pool 和
  partial residency；空 feedback 不会伪造可见页。Image source revision 变化也会令引用
  该 image 的 material row 重新发布，避免旧尺寸/identity 残留。该 producer 尚无独立提交
  引用，且其 parity 测试仍使用 test-owned bind group；当前已有的 generation/layout 门禁
 只能证明 ABI/搜索契约，不能据此宣称主 `MaterialBindGroup`/resolve 已完成真实 adapter
 端到端硬件验证；这不表示 `shading_resolve` 缺少 Material-VT 页表消费，该消费已经接线。
独立 P3 shade-cache atlas/page-table 的 resolve consumer 已接入 `shading_resolve` group 8：writer 暴露 lookup/page-table/resolve-page/chart-info/atlas，consumer 依据显式 chart provenance 执行 page-local lookup、mip fallback 与 generation/epoch/channel/atlas 校验。仍未完成的是 shade jobs 到 active page store 的生产 publication 生命周期，以及默认主 render pass 端到端硬件 readback/parity；不能由独立 consumer slice 宣称 P3 shade-cache 系统闭环完成。
  当前已接入主 visibility attachments → readback → typed demand registry 的真实 GPU
  feedback bridge，并由材质 producer 消费；无有效 feedback 时仍保留确定性的受限 bootstrap。
  尚未完成的是把完整主 render pass（而非 production group-1 + test-owned wrapper）纳入
  真实 adapter 端到端门禁。

---

## 12. 性能 / 效果 / 易用性权衡总表

| 维度 | 重构前 | 重构后 | 收益来源 |
|---|---|---|---|
| 模型线数 | 固定线 + 不固定线（二分） | **一条**开放 über | §6 烘焙单一化 |
| 全局硬顶 | `MAX_LOBE=7`/`MAX_TEX=8`/`MAX_DEPTH=4` | **无**；界=每材质编译期特化 | §6/§8 |
| 作者自由 | 内部 IR 手搓，深度≤4 拒绝 | OpenPBR/MaterialX，层数/瓣类不限 | §4 作者层 |
| 降级方式 | （无统一机制） | 纹理预过滤 + 高光抗锯齿 + 采样缩放（**无损,无塌缩,无 per-pixel 裁剪**） | §7 |
| 外观一致 | 塌缩/裁剪会走样（已否决） | 全程同模型，物理一致 | §7.3 |
| 性能确定 | über worst-case 全瓣 | 每材质静态特化 + per-tile 分类 | §7.2/§8.3 |
| permutation 治理 | — | 内容哈希去重 + archetype 聚类 + 按需编译 + über 回退 | §8.4 |
| 跨平台 | wgpu+WESL 已达成 | 维持；VT/补偿走 compute 可测 | §9/§11 |
| 高端画质 | 单散射丢能量 | 多散射补偿 + 开放瓣扩展 | §10 |
| 纹理规模 | 8 槽硬墙 | 虚拟纹理（复用现有，无槽上限） | §9 |
| 回归安全 | CPU golden + WESL twin | 维持并覆盖烘焙/VT/补偿/变长解包 | §11 |

---

## 13. 落地路线图（破坏性，分阶段）

> **光学组合是本次材质重构的正式交付项**。按 §17.7.7 推进：L0 的 IR 和独立参考可与现有 P0 并行，L1 的默认 Native 接线依赖单块对照基线，L0–L3 全部通过后才算核心能力交付；L4 为后续高端扩展，不阻塞核心重构验收。

> **执行优先级修订（2026-10-21；覆盖下表较早的 P0/P1/P2 排序，不改变各条的功能定义）**：按生产闭环和当前 code-truth 排序，不按局部 BSDF 数量排序。
>
> 1. **P0 — 唯一实时材质生产链闭合**：`MaterialArtifact → SurfaceData → ShadingPlan → shader package/PSO → classification → shading resolve → composition → TAA/history → final output` 必须经同一个生产 `SceneFabric / FrameGraph` 执行，并以完整帧 GPU readback 验收。内部先后：schema/ABI/codegen 单源与生产 consumer 一致；Material-VT source→residency→upload→completion publication→material row→resolve 生命周期闭合；über response/composition/history 与主帧调度闭合。不得用局部 wrapper、link-test 或孤立 kernel 代替全帧证据。
> 2. **P1 — 全帧质量与性能门禁**：specular AA 图像级门禁、贵瓣预算对画质/成本的影响、SSS/透射质量档、GPU timing 与代表性后端验收。数值正确性和生产全帧接线分别报告。
> 3. **P2 — Lighting/GI 的权威材质求值**：secondary hit 必须带可验证的 instance/geometry/material generation identity，重建 UV、平滑法线/切线并消费同一材质 ABI；覆盖 Lit、纹理、动态通道与 emissive。当前预烘焙 triangle radiance / untextured Builtin Unlit slice 不算完成。
> 4. **P3 — 作者链完整性**：完整 MaterialX graph/节点求值与 procedural→VT、`author_node`/nodedef 真正映射和往返、编辑器集成。明确拒绝 unsupported node 是安全行为，不等于支持了完整节点集。
> 5. **P4 — 完善 path-traced reference parity**：独立 `reference_pt::OpenPbrMaterial` 已覆盖 base/EON、metallic/specular、transmission、coat、sheen、subsurface、thin-film/iridescence、glint 的响应，并有五类 proposal 的混合 `sample/pdf`；后续工作是把这些已实现响应扩展到 adapter 的逐瓣/组合 conformance、真实纹理与材质提取、多 bounce 场景图像 parity、GPU/backend parity。它不进入实时运行时依赖，也不替代生产路径验收。
> 6. **P5 — 长期能力**：shade-cache 扩展、temporal reuse、spectral rendering、随机单瓣采样与高级压缩/缓存；只有 P0–P2 的生产闭环有证据后再扩张。
>
> `M0` 编译、测试与生成物一致性是所有阶段持续有效的准入门禁，不另算一项材质功能。2026-10-21 的本地复验仅通过 schema 32、codegen 4 产品、header ABI 4、authoring 39 项；全量 render-material test 因磁盘不足未执行完成，scene 全帧/跨后端门禁也未执行，因此上述生产阶段仍为进行中。

| 阶段 | 内容 | ABI 影响 | 优先级 |
|---|---|---|---|
| P0-a | 多散射能量补偿 + furnace CI 门禁 | 无（改 BSDF+测试） | P0 |
| P0-b | 高光抗锯齿（Toksvig/LEAN）接入 über | 无 | P0 |
| P1-a | 距离 LOD 全面切到 VT mip（`MAX_MATERIAL_TEXTURES` 已随 P1-c 删除）。**第一片：解析式逐像素纹理 LOD 已落地**（compute resolve 无导数 → 由三角形投影解析求 `dUV/dx`/`dUV/dy`，逐贴图取级；真机 GPU 对拍门禁），见 §7.1 / §13.a | 纹理段改 VT 页引用 | P1 |
| P1-b ✅ | ABI v5 历史项：header/分类 shader 字段同步（变长 über，无 tier/MAX）；Rust `GpuMaterialHeader` 与 5 处 WESL 镜像**逐字段同名同序**，平价门禁 `tests/material_header_abi.rs`（已落地，见 §13.a） | **破坏性 v4→v5**（版本标记已随 P1-f 首发 v5-only 字段 bump 到 5，之后 v6 增加材质纹理行 VT 元数据） | P1 |
| P1-c ✅ | 烘焙层：分层 → 纹理空间混合 → 开放 über（删闭包图/所有硬顶）；两处硬顶（闭包 slab 深度、纹理槽数）已删，GPU 纹理表改为变长行堆；分层混合 `bake_layer_stack` / `LayerStack`（任意层数、逐瓣归一、单层逐位恒等、逐纹素零分配）已落地（见 §13.a） | 内部，删 `MAX_CLOSURE_SLAB_DEPTH` / `MAX_MATERIAL_TEXTURES` | P1 |
| P1-d | 置换治理：内容哈希去重 + 按需编译 + über 回退 | 工具链/PSO 缓存 | P1 |
| P1-e | 贵瓣采样数按画质档缩放（SSS/透射/多散射） | 无（pass uniform） | P1 |
| P1-f | über 参数块规范化到 **OpenPBR Surface** 瓣序（补 base_weight/specular_color/coat_color/subsurface_radius 等字段，删 `lower_standard_material`） | 内部布局（v5 lobe ABI） | P1 |
| P1-f2 ✅ | **OpenPBR 默认值对齐**（8 项：`base_color` 0.8、`specular_roughness` 0.3、`coat_roughness` 0、`coat_ior` 1.6、`coat_darkening` 1、`subsurface_color` 0.8、`emission_luminance` 0、`emission_color` 白）：schema `default` ↔ `GpuSurfaceParameters::default` ↔ 各 lobe / `SurfaceSample::default` 四处同步 + 金标准重基线，使"未作者字段"也规范一致（§4.4；已落地，见 §13.a） | 内部（改默认值） | P1 |
| P2-d | **thin_film 虹彩瓣**落地（开放瓣首验：新位 + 3-word 块 + furnace/对拍） | 内部 enum 开放化 | P2 |
| P2-e ◐ | 四线正交落地：`Illumination` 四值 + `custom_program` 钩子 + 混合线逐区域 illumination（per-tile 分类消化发散）；**逐区域 illumination 运行时首片已落地** | 运行时/分类 | P2 |
| P2-a ◐ | OpenPBR/MaterialX 作者前端 + archetype 模板（兼作置换聚类锚点）；已落地受限结构解析与 loss-aware runtime adapter，见 §13.a.1 | 新 crate | P2 |
| P2-b ◐ | 作者节点图烘焙到 VT（noise/curve/blend 固化）；**首片已落地**：受限 MaterialX procedural graph → runtime `MaterialGraph` → RGBA8 mip chain / Material-VT source snapshot | 工具链 | P2 |
| P2-c | 开放瓣词汇表扩展机制（新 lobe 作为一等成员接入静态置换） | 内部 enum 开放化 | P2 |
| P3-a | 解耦着色地基：纹理空间着色 pass，着色结果写入 VT 页缓存（复用 `texture_streaming`） | 新 pass/缓存，不改 ABI | P3 |
| P3-b | 先解耦视角无关项（diffuse/SSS/emission/GI 辐照度），高光仍走屏幕空间 | 分离求值 | P3 |
| P3-c | 缓存失效 + 时序复用 + mip LOD 策略（光照/动态变化时的页重算） | 调度/一致性 | P3 |
| P1-g | 自描述反射瓣 schema：lobe 定义（字段名/位宽/置换 key）数据化，解包/分类/对拍从 schema 生成（§17.5） | 工具链+内部布局 | P1 |
| P2-f ✅ | 超集合规门禁 + 向下投影导出器（§4.5/§17）：**参数块层 + 响应层均已落地**——独立 oracle（规范逐式转写、与实时零共享）+ **白炉能量门禁覆盖规范 §Testing 全部配置**（principled 8 + Cloth(fuzz) + Subsurface，共 10 个，全部 1.00±2%）+ **真机 GPU 对拍**（`albedo_table_gpu_parity`，4 张表 × 561 采样点）。全部对齐在**语义/标识符/能量不变量**层，不照抄参考计算路径（各向异性宽度映射等仍用引擎统一实现，规范曲线只作对照）。`refracted_coat_dir` 是规范给出的**与 `specular_ior_ratio` 二选一**的等价路径，Prism 选后者，不属缺口 | 新测试+导出路径 | P2 |
| P2-g | 运行时动态参数通道（wetness/snow/damage/dissolve 等少量动态轴，烘焙静态 über + 运行时解析式调制，§17.1）。**第一片已落地**：header 4 word 动态段 + 四轴解析调制（CPU/WESL 孪生）+ dissolve 覆盖度接进 alpha test / OIT blend + 真机对拍，见 §13.a | header 加动态段 | P2 |
| P2-h ◐ | 原理化分层 BSDF（coat/base 能量耦合 + coat_darkening，§17.2）：实时 CPU/WESL 与 GPU resolve 有局部实现；独立 path-traced reference 已有多瓣 OpenPBR 响应、路径传输与混合采样，adapter 已能映射多瓣 OpenPBR 输入，并对 EON/clearcoat 受限输入做 CPU 对拍 | 剩余 adapter 的逐瓣/组合 parity、真实材质/纹理提取、GPU/backend 与场景 parity；不是待建基础 reference | P2 |
| P3-d | 光谱提升（hero-wavelength，仅 RT twin / 离线参考，不进实时主线，§17.3） | 无（RT-only 分支） | P3 |
| P3-e | 随机单瓣采样（blue-noise，贵瓣按预算随机选瓣 + TAA，§17.4） | 无（pass uniform） | P3 |
| 开放瓣 | glint / 测量 BRDF·BTF 瓣作为开放词汇表成员落地（§17.6）。**两者均已全链落地**：glint（槽 17，计数式估计量接进 über 高光）与测量 BRDF（槽 18，纹理行 provider + 图集三线性查表，逐光源进 principled 积分器），见 §13.a | 内部 enum 开放化 | P2+ |
| P1-h ✅ | **PCM 地基**：ABI v5 加 4 word 扩展摘要 `extensions_{used,required}_{low,high}`；OpenPBR 核心瓣自举为 `KHR` 命名空间项（§5）。**已全部落地**（见 §13.a）：九类 kind 统一进注册表 —— `lobe`(8)/`channel`(4)/`response_mode`(3)/`cache_aux`(1) 为 **header 常驻**（占 64 槽摘要），`provider`(2)/`transfer`(1)/`downgrade`(1)/`composite`(1) 为 **identity-only**（烘焙/pass 期解析，零摘要槽，§5.2）；`author_node` 已有受限纯数值实例，完整节点词汇和编辑器前端仍未闭合。每类带类型化 hook ABI（`hooks.rs`：stage + 对拍义务）与 §17.2 能量策略；能力协商 + 单源平价门禁 + response-mode↔`Illumination` 平价门禁 | **ABI v5 header 增量**（header 加摘要；v6 仅增加纹理行字段） | P1 |
| P2-i | 全 kind manifest 格式（§17.5 schema 升级）+ codegen（解包/分类/对拍从 manifest 生成）+ MaterialX nodedef 往返 | 工具链+内部布局 | P2 |
| P2-j | **response-mode 分类注册化**（步骤 2 类数从定值改为注册驱动固定表，§5.2；唯一动热路径项，单独立项） | 分类 shader/运行时 | P2 |
| P2+ 扩展点 | transfer / cache-aux / provider / downgrade / composite 五类逐类接入 PCM；glint/测量/水彩描边作各 kind 首样例；thin_film 走完 `EXT_→KHR_` 晋升路径（§5） | 内部（烘焙期单态化） | P2+ |

### 13.a 实现进度（滚动更新 · code-truth）

> 下表只记录**已落地到代码并带测试门禁**的项；设计未动工的项一律按上面的路线图状态为「未开始」。实现以仓库代码为准，与本文叙述冲突时以代码为准。

**✅ 已完成**

- **P1-d 第一片：后台按需编译 + 冷置换全瓣 über 回退 + 有界编译队列**（§8.4）
  - **动机**：内容定义开放后，冷 permutation 不应在首个可见帧同步阻塞渲染线程；未命中时也不能丢画面。原 `PipelineCache` 只有同步 `get_or_create`，`MeshPipelineSpecializer` 直接在同帧编译。
  - **做法**：`PipelineCache` 变成 **ready / pending / waiting / canceled / failed** 状态机；`PipelineCompiler` 是独立 seam，生产实现把 `Arc<Device>` 交给单 worker 线程，worker 只做 `create_render_pipeline`。`resolve_or_request` 命中特殊置换就返回 `Ready`；未命中先同步准备/复用一个 **全瓣 über fallback PSO**，返回 `Fallback`，同时把精确 PSO 放入按 `MAX_IN_FLIGHT_COMPILES` 限制的队列。每帧 `pump_pipeline_compiles` 在 `PrepareResources` 取回完成项，下一次 lookup 自动切到 `Ready`。
  - **回退语义**：`full_lobe_fallback` 保持 `Illumination` + `render_class`，把 live lobe set 扩到 `LobeMask::all()`；fallback 的 shader identity 也来自完整 `SpecializationId`，因此 provider 可据此选择全瓣 über 入口。精确 PSO 未就绪时绘 fallback，绝不跳 draw；完成后按 content key 精确切换。
  - **安全/性能边界**：后台在飞编译数有界（排队而非无界 channel 堆积）；worker 拥有自己的 device `Arc`，runtime 仍拥有生命周期；drop 时关闭 channel、等待在飞编译；取消/过期结果立即 `destroy_render_pipeline`，不泄漏。引擎侧 `PipelineCache::prewarm` / `MeshPipelineSpecializer::prewarm` 已提供热门置换批量预热 API，P2-a 编辑器模板只需提供 archetype 的 hot key 集合。
  - **顺带修掉真实 bug（bin-class 丢瓣）**：`SpecializationId::bin_class` 原先只保留 17 个 lobe bit（`0x1_FFFF`），而开放词汇表已到 `MEASURED_BRDF` bit 18；glint/measured_brdf 的置换会在 bin 路径被折叠。现扩为 19 bit / `BIN_CLASS_BITS = 29`，并用 `1 << 18` round-trip 门禁钉死。
  - **门禁**：`prism_render_material` **851+2+1+7+6**；`prism_render_app --lib` **114**（含异步 fallback→ready、4-job 背压、prewarm 批量、full-lobe 展开、真机 worker cold-compile 验证）；`prism_render_visibility` **122**、`prism_render_runtime` **12+1**；`prism_render_scene --lib` 1602；真机 `PRISM_REQUIRE_GPU=1` 下 `wgpu_pipeline_worker_compiles_a_cold_specialization_in_the_background` 跑真实设备。材质 GPU 全包复验 **72 passed / 2 ignored**。

- **P2-i 第六类 kind 组：identity-only extensions 声明化（provider / transfer / downgrade / composite + author_node 词表）**（§5.2 / §17.5）
  - **动机**：`PRISM_IDENTITY_ONLY` 里的 provider / transfer / downgrade / composite 仍完全是 `builtin.rs` 手写表；它们没有 header slot，但身份、namespace/vendor/stability、caps、view-dependence 与 promotion 语义和其他 kind 完全相同，不能因为“不占槽”就留在 schema 之外。
  - **做法**：新增 `IdentityKind`（provider / transfer / downgrade / author_node / composite）与统一的 `[[identity_extension]]` record；`validate()` 让这些行与 lobe/channel/response_mode/cache_aux 共用同一个全局 uid 空间；codegen 产出 `IdentityExtensionLayout` + `SURFACE_IDENTITY_EXTENSIONS`（按 kind、id 排序）。当前 `author_node` 已有受限纯数值实例及 canonical alias 语义映射；完整节点词汇、任意 shade-time 语义和编辑器接入仍归入 §4 作者链未完成项。
  - **平价门禁**：`pcm_parity` 双向校验 5 条已注册 identity-only 行（2 provider + transfer + downgrade + composite）的 uid、kind、namespace、vendor、stability、requires_caps、view_dependent，并断言它们全部保持 `registry_slot() == None`（identity-only 不得偷占 header 摘要）。
  - **门禁**：`prism_material_schema` **19**；`prism_render_material` 851+2+1+**7**+6；`prism_material_pcm` 28；`prism_render_shading --lib` 3377；`prism_render_scene --lib` 1602；真机 GPU 全包 **72 passed / 2 ignored**。

- **P2-i 第五类 kind：cache_aux + channel manifest 补全（header 常驻非-lobe 四类统一槽位空间）**（§5.2 / §14.3 / §17.5）
  - **动机**：channel record 此前只声明 uid/header word/default，没有声明它在 PCM header digest 里的 `registry_slot`、namespace/vendor/stability、caps 与 view-dependence；cache_aux 则完全没有 schema record。于是“哪些 runtime-read 非-lobe 行存在、占哪个槽、需要什么能力”仍有一部分只手写在 `builtin.rs`。
  - **做法**：`Channel` 补齐 `registry_slot`/`requires_caps`/`view_dependent`（`ChannelLayout` 同步生成）；新增 `CacheAux` + `[[cache_aux]]`，codegen 产出 `CacheAuxLayout` + `SURFACE_CACHE_AUX`；`validate()` 用一张共享 `header_slots` 表机检 channel/response_mode/cache_aux 三类槽位互不碰撞，uid 仍在全目录唯一。
  - **平价门禁**：`pcm_parity` 逐行校验 channel 与 cache_aux 的 uid、kind、slot、namespace、vendor、stability、requires_caps、view_dependent，并断言三类 schema 槽位在最后一个扩展 lobe 之后**致密铺满、无空洞**——把“新 kind 能不能悄悄和通道撞位”变成构建期事实。
  - **门禁**：`prism_material_schema` **18**；`prism_render_material` 851+2+1+**6**+6；`prism_material_pcm` 28；`prism_render_shading --lib` 3377；`prism_render_scene --lib` 1602；真机 GPU 全包 **72 passed / 2 ignored**。

- **P2-i 第四类 kind：response_mode 声明化（PCM 注册表 + 分类表 + 双平价门禁）**（§5.2 / §17.5）
  - **动机**：`Kind::ResponseMode` 的 uid、槽位、namespace/stability、view-dependence、capability 和 illumination 映射此前分散在 `builtin.rs` 的手写表与 `classification.rs` 的 UID `match` 中；这是 P2-i 里最后一类“运行时真会读、但 schema 还没有声明”的 header 常驻 kind。
  - **做法**：`surface.toml` 新增 `[[response_mode]]`（`id`/`uid`/`illumination`/`registry_slot`/`namespace`/`vendor`/`stability`/`requires_caps`/`view_dependent`）；`SurfaceSchema` 增 `response_modes`，`validate()` 机检 uid 全局唯一、slot 唯一、illumination 唯一；codegen 产出 `ResponseModeLayout` + `SURFACE_RESPONSE_MODES`（按 registry slot 排序），并受 freshness 门禁约束。
  - **分类接线**：`ShadingClassTable::from_registry` 不再手写 UID→illumination `match`；`response_mode_rows` 遍历 schema 表，用 `Illumination::from_name` 解析声明名，并双向检查 PCM 注册表（缺行/错 kind/错 slot/未知 illumination/声明 `lit`/缺非默认 variant 全部建表期报错）。热路径 `classify_material_header` 与穷举平价、WESL `CLASS_*` 平价门禁保持不变。
  - **门禁**：`prism_material_schema` **18**；`prism_render_material` 851+2+1+5+6；`prism_material_pcm` 28；`prism_render_shading --lib` **3377**（新增 4 条 response-mode 响亮失败门禁 + 轴名往返）；`prism_render_scene --lib` 1602。真机（越沙盒 `PRISM_REQUIRE_GPU=1`）材质 GPU 全包 **72 passed / 2 ignored**。

- **P2-i 第三类 kind：closure 声明化（lobe → shading bucket 的链接进 schema + codegen + 响亮错误）**（§5.2 / §17.5）
  - **动机**：分类表里 `subsurface`/`clearcoat`/`sheen` 三个闭包桶仍靠 `has_lobe("...")` 手写 lobe id 匹配；schema 已经拥有 lobe 目录，却让分类侧再写一份身份字符串，正是 §17.5 要消灭的漂移面（改 lobe id / 增闭包时两边不会同时失败）。
  - **做法**：`Lobe` 增 `#[serde(default)] closure: Option<String>`；`clearcoat`/`sheen`/`subsurface` 三个规范瓣在 `surface.toml` 声明自己的 closure 名；`validate()` 机检名字**非空**且**全局唯一**（一个 closure 只能有一个 owner）；codegen 新增 `SURFACE_LOBE_CLOSURES: [(&str, &str); N]`（按 lobe 规范顺序发射），并在生成后由 freshness 门禁守字节稳定。
  - **分类接线**：`ShadingClassTable::from_registry` 不再硬编码 lobe id，而是遍历 `SURFACE_LOBE_CLOSURES`，用 shading 侧自己的 `closure_from_name` 把声明名解析成 `ClosureKind` + `MaterialShadingClass`；行序仍按引擎的 most-specific-first（subsystem hair 行无条件保留，然后 subsurface → clearcoat → cloth）稳定。未知名字新增 `ClassTableError::UnknownClosureName`，在**管线构建期**响亮失败，绝不静默把一个声明过的桶丢进 default。
  - **门禁**：`prism_material_schema` **15**（新增空 closure / 重复 closure owner / codegen 表形状）；`prism_render_shading --lib` **3373**（新增未知 closure 名响亮报错；既有穷举平价与 WESL `CLASS_*` 平价全部保持）；`prism_render_material` 850+2+1+5+6（含 codegen freshness）；`prism_material_pcm` 28；`prism_render_scene --lib` 1602。真机（越沙盒 `PRISM_REQUIRE_GPU=1`）：硬件解码 66 + 纹理 LOD / glint / 动态通道 / 测量 BRDF / 单瓣采样器各 1。

- **P2-i 第一片：channel 类声明化（lobe 之外的第二类进 schema + codegen + 三向平价门禁）**（§17.5 / §17.1）
  - **动机**：运行时动态通道的四个事实（uid、落在哪个 header word、中性默认、有效域）此前分散在三处手写——PCM 内置目录、`GpuMaterialHeader` 的 `dynamic_*` 字段、`DynamicChannels` 的默认值——正是 §17.5 要消灭的那类漂移面。
  - **做法**：`surface.toml` 新增 `[[channel]]` 记录（`id`/`uid`/`namespace`/`vendor`/`stability`/`header_word`/`default`/`valid`），`SurfaceSchema` 增加 `channels` 与 `Channel` 模型，`validate()` 机检：**word 唯一且致密铺满 `0..n`**、uid 在**全目录**（含 lobe）唯一、默认必须是标量；codegen 新增 `ChannelLayout` + `SURFACE_CHANNELS`（按 header word 排序），生成物仍受 freshness 门禁约束。
  - **三向平价门禁**（`tests/pcm_parity.rs`）：schema 的 channel uid ↔ PCM 内置目录的 `Kind::Channel` 行（uid/kind）、word 顺序 ↔ `SURFACE_CHANNELS` 的 `header_word`、声明默认 ↔ `DynamicChannels::NONE`（四个 0）——三者任一漂移即构建失败。
  - 门禁：`prism_material_schema` **13**、`prism_render_material` 850+2+1+**5**+6、`prism_material_pcm` 28、`prism_render_shading --lib` 3372、`prism_render_scene --lib` 1602（生成的 `material_unpack.wesl` 未变，通道不进参数块）。

- **P2-e 第一片：custom 响应的运行期退化（`custom_program` 的第一个读者）**（§3.5.4 / §5.2）
  - **规范语义**：§3.5.4 说"不实现 `respond_custom` → 自动全屏幕空间安全退化"。此前 `Illumination::Custom` 一律分类进 `Custom` 桶，而 `custom_program`（header 里那个句柄）**没有任何 shader 读者**——也就是说，一个没有程序的 custom 材质会占用一个"名字叫 custom、实际跑的是同一条 principled 积分器"的桶，既浪费分桶也误导诊断。
  - **修法**：类表新增 `ShadingClassRule::CustomProgram`——`Illumination::Custom` **且** `custom_program != u32::MAX` 才进 `Custom` 桶；没有句柄时**落到 default 行**（即共享的屏幕空间 über 路径，与它本会跑到的那条完全一致）。`classify_material_header`（热路径特化）与出货 `material_classification.wesl` 同步实现同一语义。
  - **门禁**：穷举平价门禁新增 `custom_program` 轴（0 / 有效句柄 / `u32::MAX`），与 illumination × render-class × 闭包组合一起扫；分类单测同时钉住"无句柄 → Principled / 有句柄 → Custom"。
  - 门禁：`prism_render_shading --lib` **3372**、`prism_render_scene --lib` **1602**（WESL 分类同构）、`prism_render_material` 850+2+1+4+6、`prism_material_pcm` 28。

- **P2-j：响应模式分类表注册化（类集/类数单一来源 + 双平价门禁）**（§5.2）
  - **类集来自注册表**：`ShadingClassTable::from_registry(PCM 注册表, lobe 目录)` 在管线构建期建表——专属子系统桶（`Water`/`Hair`）优先（不看 illumination），再按**注册槽顺序**放 `Kind::ResponseMode` 的行（unlit/npr/custom，**类数来自注册表**），随后是『最具体优先』的 `Lit` 闭包桶（`subsurface`/`clearcoat`/`cloth` 只在 schema 声明该 lobe 时存在），末行 default。注册了 response-mode 却没有实现 → **建表报错**（`UnhandledResponseMode`），杜绝注册即静默归类。
  - **热路径不变 + 穷举平价**：`classify_material_header` 仍是零分配特化实现，新增**穷举门禁**（is_active × render-class（含非 surface）× illumination（含非法值）× 闭包掩码（空/满/每个单 bit/每对））把两者逐例对齐；写门禁时抓到并修正一个真实顺序细节：**render-class 行必须先于 illumination 解析**，否则 illumination 越界的 Hair 材质会被拒而不是绑定自己的桶。另一条门禁直接读**出货 `material_classification.wesl`**，断言 `CLASS_*` 常量与表行 id 一一对应、且 shader 不含表外类。
  - **类数与容量分离**：`class_count()` = `max(id)+1` 并要求 id 致密铺满（work plan 按 id 索引），`validate(capacity)` 同时机检致密性与容量（放不下 = 构建错误）；分类 pass 的 `class_count` 参数改读**缓存一次**的表。今天类数 == 容量，行为逐位不变，§8.5 occupancy 不受影响（桶数/分支/逐像素分类未改，变的只是策略来源）。
  - 门禁：`prism_render_shading --lib` **3372**（11 条分类门禁，含穷举平价与 WESL 平价）、`prism_render_scene --lib` **1602**、`prism_render_material` 850+2+1+4+6、`prism_material_pcm` 28、`prism_material_schema` 13。

- **P2-c 第二片：测量 BRDF·BTF 开放瓣全链落地（ABI → provider → 双线响应）**（§17.6）
  - **ABI（提交 `abdd86ea3`）**：`measured_brdf` 成为 schema 一等 lobe（`PRISM` 槽 18、4 word、experimental）：`measured_weight`（`independent`：数据自带能量）、`measured_phi_d`（表宽高表达不了的差方位分辨率）、`measured_scale`（表→渲染单位）＋pad。生成 10 瓣/19 槽表；material crate 的 `GpuMeasuredBrdfLobe`/`LobeMask::MEASURED_BRDF`/参数块装卸臂/bake `Group` 同步。**瓣子区增长把非瓣行整体上移一位**（动态通道 19..22、response-mode 与 cache-aux 23..26）——这正是 `pcm_parity` 的"非瓣槽必须在最后一个瓣之后 + 瓣子区必须致密"不变式在起作用，同时**能量策略平价断言立刻抓到**手抄的内置策略漏了新行的 `independent`。
  - **provider = 材质纹理行**：`MEASURED_BRDF_SEMANTIC = 9`（material crate 定义、Bevy 枚举编译期钉住、shading 侧常量编译期断言相等、WESL 常量同名），着色器扫材质自己的纹理行取 bindless 槽——与 face-SDF 同一套路，所以 ABI 不需要槽位索引（堆重排不会致陈）。图集契约：宽=`theta_h`、高=`theta_d`×`phi_d`，纹素 `(i, j*phi_d+k)` = 单元 `(i,j,k)`。
  - **双线响应（提交 `549d11257` 之后的同族工作）**：`measured_lobe.wesl` 用整数 `textureLoad` 取 8 个包围纹素（不让硬件预滤波 BRDF 表）后走 `measured_brdf.wesl` 的 Rusinkiewicz→网格→三线性核；CPU `prism_render_shading::measured_lobe` 用同一形状。两边都在 **principled 积分器**里逐光源相加；权重 0 / 未绑定 / 地平线下 / 零辐照度精确归零，未作者过的材质逐位不变。
  - 门禁：`prism_render_shading --lib` **3358**（3 条 lobe 单测 + 1 条 `resolve_pixel` 端到端：绑定表后变亮、权重 0 时与未绑定逐位相等）、`prism_render_scene --lib` **1602**（resolve 链接 `measured_lobe.wesl`，模块图无环）、`prism_render_material` **850+2+1+4+6**、`prism_material_pcm` **28**；**真机图集对拍已落地**（`prism_render_material_gpu/tests/measured_brdf_gpu_parity.rs`：从 CPU 表打包出**真实 2D 图集纹理**（宽=`theta_h`、高=`theta_d`×`phi_d`），把出货 WESL（`measured_lobe.wesl` + `measured_brdf.wesl` + `brdf.wesl` 的真实结构）编成 compute kernel，在真机上对一张光照方向网格逐通道与 CPU 金标准对拍 ≤1e-4 相对，并断言网格**非空**（避免全零响应的空洞通过）。该门禁同时确认了出货路径需要的两个设备特性（`TEXTURE_BINDING_ARRAY` + 采样纹理数组非均匀索引）与绑定数组元素上限——即 bindless 材质堆真正跑起来所需的那组条件）。

- **P2-g 全链：运行时动态参数通道（ABI 段 → 解析调制 → alpha/rim 分半接线 → 真机对拍）**（§17.1）
  - **ABI（第一次提交，`af3ef0a70`）**：`GpuMaterialHeader` 加 4 个 word `dynamic_{wetness,snow,damage,dissolve}`（`f32` 位播，92→108 B，仍是致密 `u32` 数组——这正是逐字段镜像门禁检查的形状）。它们是 header 里唯一会随运行时状态变化的部分：写这四个 word + 标 dirty 就重传该行，**不重发布 record、不 bump generation**（可见性缓冲的校验照旧成立）、不动编译期置换。`DynamicChannels` 是这段的类型化脸面，`to_words()` 在打包处执行契约（非有限→惰性、其余钳 `[0,1]`），于是热路径无需 per-channel NaN 判断。`MaterialRegistry` 把值放在 record **旁边**而不是里面（record 是烘焙契约、这些每帧在变），`set_dynamic_channels` 是唯一不走 `publish` 的变更且**幂等**（每帧重申状态不应每帧重传），`publish` 会把该行重置为惰性（新烘焙 = 新材质，昨天的湿度不能漏上来）。
  - **调制（第二次提交，`549d11257`）**：四轴按固定顺序 `wetness → snow → damage → dissolve` 解析重映射既有 über 字段（水的 IOR、雪的冷白/粗糙、崩坏的粗糙度与 coat 破坏、切线的自发光边），**零新增作者参数**；每轴 `0` 经 per-**材质**（非 per-像素）旁路逐位恒等，所以没驱动过通道的材质逐位不变。`dyn_mix` 特意写成 `a*(1−t)+b*t` 而非 WESL 内建 `mix`：后者在 `t == 1` 不精确，而满雪必须就是雪 albedo、满战损必须就是崩坏粗糙度 —— 两端点逐位精确。
  - **dissolve 分半（真实架构约束，不是拆东墙）**：GPU 的 `SurfaceSample` 没有 opacity 字段（着色 resolve 产出辐亮度）；覆盖度这一半落在消费 alpha 的 pass（`dynamic_mask.wesl::dyn_dissolve_coverage` 被 `opaque.wesl` 的 alpha test 与 `transparent.wesl` 的 OIT blend 乘进 alpha），切线这一半留在 `dynamic.wesl`，且用**同一个 coverage 值**的互补峰 —— 可见边缘与覆盖边缘不可能对不上。蒙版是**量化单元哈希**（与 glint 同一套 hash 链）：无需美术画图、无需额外 binding、亚单元不闪烁、两线逐位一致；`transparent.wesl` 为此把 UV 作为 inter-stage varying 带上（非顶点布局变更），无 UV 网格退化为常量单元（整材质淡出，绝不出垃圾）。
  - 门禁：`prism_render_shading --lib` **3355**（9 条调制单测 + 1 条 `resolve_pixel` 端到端：证明 header 的四个 word 真的走到被着色像素，且全零逐位恒等）、`prism_render_scene --lib` **1602**（resolve / alpha-test / blend 三条管线都在**注入真蒙版代码**的前提下编译）、`prism_render_material` **850+2+1+4+6**；真机（越沙盒 `PRISM_REQUIRE_GPU=1`）material_gpu **66** + 动态通道对拍 **1**（逐字段 + 覆盖度，全部从出货 WESL 抽源码）+ glint 对拍 1 + 纹理 LOD 对拍 1。

- **P2-c 第一片：glint 开放瓣全链落地（ABI → 双线着色 → 真机对拍）**（§10 / §17.6）
  - **ABI（第一次提交，`a6b4a8639`）**：glint 成为 schema 一等 lobe——`uid = org.prism.lobe.glint`、`PRISM` 槽 17、`words = 4`、`stability = experimental`；四个字段 `glint_weight`（`coupled`）/`glint_roughness`/`glint_density`/`glint_bin_half_width` 全部 `view = dependent`。codegen 生成 9 瓣/18 槽表与 `material_unpack.wesl`，material crate 加 `GpuGlintLobe`（`Default` 与 schema 默认逐字一致）、`LobeMask::GLINT`、参数块装/卸臂，bake 层的 `Group` 同步学会新瓣。
  - **顺带修掉两处结构性隐患**：① 扩展区是**一个**槽空间，kind 不能交错——schema 的 `[[lobe]]` 表拥有从 `EXTENSION_SLOT_BASE` 起的**致密瓣子区**，其它 kind 必须在最后一个瓣之后分配，四个动态通道因此从 17..20 移到 18..21；`pcm_parity` 新增断言：任何非 lobe 槽落进瓣子区、或瓣子区不再致密，直接构建失败（这类"新瓣悄悄与通道撞位"的 bug 不可能再静默发生）。② 三处"只有 FACE 是扩展瓣"的硬编码断言改为从位区划分 / schema 表推导，下一个瓣不会把它们落下。
  - **着色接入（第二次提交，`6b33cd7e7`）**：估计量泛化为**任意密度驱动**（`glint_ndf_from_density` / `glint_ndf_blended_from_density`），über 的**各向异性**高光也保持无偏；`SurfaceSample` 增四个授权字段 + 两个 shade-time 输入（`glint_cell`、`glint_footprint_area`），GPU resolve 从 `geometry.uv` 与 **P1-a 的解析 UV 雅可比行列式**填充，CPU 金标准经 `ResolveInput::uv_footprint_area`；足印未知或权重 0 都逐位退回光滑瓣，老金标准零回归。
  - **真机门禁抓到的两个真 bug**：① `glint_bin_solid_angle` 的字面 `1−cos` 在几毫弧度的窄锥上灾难性相消（丢 3–4 位有效数字），改半角恒等式 `2sin²(hw/2)` 后 CPU/GPU 全链一致性从 ~1e-4 提到 ~1e-7；② WGSL 里 `array<vec3<f32>>` 的元素步长是 **16 字节**而非 12，对拍测试自己先踩中（每个元素之后全部错位）——测试改为 vec4 传参并在注释里记录。
  - 门禁：`prism_render_shading --lib` **3346**（含 4 条新集成门禁：足印恒等 / 确定性与空间·方向去相关 / §10 能量契约 512 cell 集合均值 20% 内等于光滑瓣且过半单次求值不同 / 小片粗糙度去相关旋钮）、`prism_render_scene --lib` **1602**（WESL 含 glint import 全 specialization 编译+链接）、`prism_render_material` **848+2+1+4+6**；真机（越沙盒 `PRISM_REQUIRE_GPU=1`）`prism_render_material_gpu` **66** + glint 对拍 **1** + 纹理 LOD 对拍 **1**。

- **P1-a 第一片：解析式逐像素纹理 LOD（compute resolve 的 mip 选择）**（§7.1 / §10）
  - **问题（code-truth）**：材质 resolve 是计算 dispatch，拿不到硬件导数，`sample_texture_slot` 一直用显式 `textureSampleLevel(..., 0.0)` —— 材质贴图**在任何距离都采 mip 0**，即满带宽 + 满走样，与 §7.1"带宽随距离下降"正好相反。
  - **做法（解析而非估计）**：resolve 已有三角形三顶点（位置 + UV）与本帧 `clip_from_world`；投影到屏幕后，重心坐标在三角形上仿射 ⇒ 其梯度是常量，由 2×2 屏幕边矩阵求逆得到精确 `dUV/dx` / `dUV/dy`，再按标准 GPU 规则 `lod = log2(max(‖dUV/dx·dims‖, ‖dUV/dy·dims‖))` 取级。`dims` 用**每张贴图自己**的 `textureDimensions`，所以同一材质上的 256² 查询表与 4K 反照率各自走各自的 mip 链。
  - **代码**：CPU 金标准 `pkg/prism_render_shading/src/texture_lod.rs`（`texture_uv_gradients` / `texture_lod` / `triangle_lod`，9 条单测）；WESL 孪生 `pkg/prism_render_scene/src/shaders/material_sample.wesl`（`prism_uv_gradients` / `prism_texture_lod` / `prism_lod_in_range`）与 `sample_texture_slot(record, uv, lod)`；消费点是 `shading_resolve.wesl` 的材质贴图折叠循环。**face-shadow SDF 显式保持 mip 0**（它是几何项用的*蒙版*，被 mip 模糊后是另一个形状的项，而非"更平滑的蒙版"，注释写明）；`ssr_repack.wesl` 保持 mip 0 并注明原因（该 pass 的 uniform 只有 `view_from_world`、没有投影矩阵，取不到屏幕足印；它是次级、时序重投影消费者）。
  - **两处实测坑（都写进代码注释并由门禁钉死）**：① 退化三角形（|det| ≤ 1e-6 px²）与眼后顶点回落到 mip 0 —— 正是补丁之前的行为，所以此改动只可能减少走样/带宽，不可能改变正常表面的材质；② 非有限输入必须用**范围比较** `x > -1e37 && x < 1e37`，`(x - x) == 0` 这类有限性惯用法会被 Metal 的 fast-math **折成常量**，实测让无限 UV 采出无限 LOD（真机对拍当场抓到）。
  - **真机门禁**：`pkg/prism_render_material_gpu/tests/texture_lod_gpu_parity.rs` 从 `material_sample.wesl` **抽取真实函数源码**编译成 compute shader，在真机上跑缩放 / 旋转 / 剪切 / 非方形 / 退化 / 非有限输入的网格，与 CPU 金标准对拍（梯度 ≤1e-6 相对、LOD ≤1e-4；非有限输入要求两侧走**同一分支**）。
  - 门禁：`prism_render_shading --lib` **3342**、`prism_render_scene --lib` **1602**（WESL 全 specialization 编译+链接）、真机 GPU `texture_lod_gpu_parity` **1 通过**（越沙盒 `PRISM_REQUIRE_GPU=1`）。

- **P1-b：ABI v5 header/分类侧对齐 + 一处真实语义漂移的修复 + 逐字段平价门禁**（§8.2 / §8.3）
  - 这是 P1-f 首发 v5-only 字段之后、在**同一个 5** 上补齐 header/分类侧的工作（不再重复 bump）：`GpuMaterialHeader` 的每个 word 与 5 处 WESL `MaterialHeader` / `PrismMaterialHeader` 镜像（`material.wesl` + `opaque.wesl` / `transparent.wesl` / `visibility.wesl` / `material_classification.wesl`）**逐字段同名同序**，绑定位布局一致。
  - **真实漂移（已修）**：Rust ABI 字段写作 `active`，而 WESL 镜像**必须**写作 `is_active`——`active` 是 WGSL **保留字**，naga 直接以 `use of a reserved word` 拒绝编译（`prism_opaque.wesl`）。若只改一侧，要么编译不过，要么（更糟）**位置绑定静默错位**：WESL 按**位置**绑定 storage 字段。统一为 `is_active`（Rust 同步改名，行布局不变）。
  - **防漂移门禁**：新增 `pkg/prism_render_material/tests/material_header_abi.rs`——纯源码文本解析，把 Rust `GpuMaterialHeader` 的 `(字段名, 类型)` 序列与**每个** WESL 镜像的序列逐一比对，并断言 `field_count * 4 == size_of::<GpuMaterialHeader>()`（header 是稠密 `u32` 数组）。任何一侧增删/换序，门禁立刻转红——§8.2 的"漂移不可能发生"由此从口号变成**编译期契约**，且工具**自维护**（不维护一份手工字段清单）。
  - 门禁：`prism_render_material`（含 `material_header_abi` / `pcm_parity` / `schema_parity` / `codegen_freshness`）、`prism_render_scene --lib` **1602**（全 specialization WESL 编译 + 链接）、`prism_render_shading --lib` **3333**。

- **P1-c：删掉烘焙层与纹理表最后两处硬顶（闭包 slab 深度 / 纹理槽数）**（§6.1 / §8.2，commit `1e9d1812b`）
  - **闭包 slab 深度上限删除**：`ir.rs` 去掉 `MAX_CLOSURE_SLAB_DEPTH`、`slab_depth` 计数与 `MaterialGraph::normalize` 的深度检查；`validation.rs` 删掉随之不可达的 `ClosureSlabTooDeep`。烘焙层把任意层数的 `Layer` / `Mix` 解析成**纹理空间混合**（§6.1 "任意层数"），那个有界 slab 是**静默的性能悬崖**而不是语义极限。新门禁断言 **64 层链正常归一化**而非报错。
  - **纹理槽上限删除**：`record.rs` / `registry.rs` 去掉 `MAX_MATERIAL_TEXTURES` 与发布期的 `TooManyTextures` 拒绝；`MaterialRecord::fixed_texture_rows` 退场。
  - **GPU 侧纹理由定长数组升级为变长行堆**：`prism_render_scene/material/buffers.rs` 的纹理表改由第二个 `ParameterHeap` 子分配的**变长行堆**（与参数 word 堆同一套机制），header 用 `texture_offset` / `texture_count` 寻址自己那一段——一个材质可引用**无上限**的 bindless 槽位。着色器早已按 `material_textures[texture_offset .. +texture_count]` 读，故**无需改 shader**。材质退役时行归还空闲表（无泄漏）。
  - **删闭包图（运行时彻底无图）**：header 的 `closure_graph_offset` 字段**删除**。它此前恒为 `0`、无任何 shader 读取、也没有对应的 blob buffer（源码注释直言 "no serialized closure-graph blob buffer yet"，是**占位**）。§6.2 要求"运行时没有图"，§8.5 要求唯一执行路径——deferred/RT 消费者与光栅路径评**同一个**打包 über `SurfaceParameterBlock`，只是光照来源切换——所以 header 不该、也不需要携带图引用。全链同步：Rust 字段 + `header()` 形参 + 5 处 WESL 镜像 + 两处诊断调用点；header 由 24 word 收为 **23 word = 92 B**（存储缓冲数组只需元素自然对齐，且更密集）。
  - 门禁：`prism_render_material --lib` **827**、`prism_render_scene --lib` **1602**、`prism_render_shading --lib` **3333** 全绿（commit 时计数）。

- **P1-c part 2：分层解析为纹理空间混合（`bake_layer_stack` / `LayerStack` / `bake_page`）**（§6.1 / §6.2）
  - 新增 `pkg/prism_render_material/src/bake.rs`：`bake_layer_stack(layers, weights)` 是纯函数核心（`&[SurfaceParameterBlock]` + 平行权重切片，全 `f32` lane 按 `Group` 分组混合）；`LayerParams` / `LayerStack` 是作者侧外壳——`LayerParams::from_record` 直接吃 `MaterialRecord`，`push` 时把胖视图**投影一次**（`from_full`），`bake_texel` / `bake_page` 逐纹素复用同一份权重 scratch。
  - **口径**（§6.1 深化）：权重 = `coverage × mask` 采样过 `sanitize_weight`；**逐瓣归一**（可选瓣只在声明它的层上归一 ⇒ 未声明层不稀释瓣形状参数）；存在性 = 正权重层声明的**并集**；`ANISOTROPY` 位与单层路径同规则按**混合值**派生；未覆盖纹素 ⇒ **中性面**；`PageBake.mask` = 页内并集 = 材质静态特化 key。
  - **单层逐位恒等**：`bake_layer_stack(&[layer], &[1.0]) == (layer, layer.lobe_mask)`（死瓣与填充 word 都一致）⇒ 块字节与"是否经过烘焙"无关，可哈希 / 去重。这条是**实现中被测试抓出来的一处真实不一致**：初版对缺席瓣写的是 `SurfaceParameterBlock::default()` 的中性值（如 `face.softness = 0.0`），而直接路径 `from_full` 保留胖值（`0.1`）——`pack()` / `to_full()` 都不看该字段（运行期行为相同），但块字节会分叉、哈希与去重会失配。已改为"有覆盖时以底层层的视图起手"，并把 mask **重置后**按混合结果重新置位（零权重层的声明不会泄漏）。
  - **性能 / 精度姿态**：`f64` 累加 + 逐纹素零分配（`LayerStack` 权重 scratch 容量在烘焙中恒定，有断言）、`n` 层同值均值**原值回绕**（3 万层用例）、给定层序**逐位确定**。
  - 门禁：`bake::tests` **12** 项（单层恒等含死瓣字节 / **逐字段中点平价**（与独立算出的中点逐 lane 比对，漏掉任何字段即红）/ 未声明层不稀释 / 并集存在性 / 未覆盖中性 / `NaN`·负·∞ 权重当 0 / 各向异性位随值 / 3 万层深栈精确且 scratch 不增长 / 页并集·uniform·未覆盖计数 / 权重规则逐位）；`cargo test -p prism_render_material` **848** + 集成门禁（`material_header_abi` / `pcm_parity` / `schema_parity` / `codegen_freshness`）全绿，`clippy -p prism_render_material --all-targets` 对该文件零告警。

- **P1-h 第一片：PCM 地基落地（lobe 类迁入注册表 + 能力协商 + header 4 word 摘要）**（§5 / §5.3 / §8.2）
  - **schema 先行**：`surface.toml` 每条 `[[lobe]]` 加 `requires_caps`，并把 `stability` 收敛为规范口径的三级（`experimental` / `candidate` / `stable`，此前 schema 里的 `draft` / `deprecated` 与 PCM 注册表的词汇表**不一致**，已删除）。codegen 把两者都烘进 `LobeLayout`（`stability` + `requires_caps`），生成物 `surface_layout.rs` 重生成、`material_unpack.wesl` 无变化。
  - **唯一策略源**：`required`/`optional` 不是作者字段，而是由 `stability` 决定——`stable` 的非 `KHR` 瓣存在即 required（弱平台上是**加载期硬错**），`experimental` 的则是 used-only（**graceful ignore**，投影回不含它的变体并报告）。这样 header 不可能声称一个材质不携带的扩展，也堵掉了"作者随手把私有瓣标 required、弱平台直接崩"的路径。
  - **一张注册表**：协商本体在 `prism_material_pcm`（九类 kind 同一张表，含命名空间位区、晋升状态机、`used`/`required` 摘要）。`prism_render_material::capability` 不再自带第二套 `Capability` 枚举，改为纯桥接：`lobe_registry()`（schema 表 → `ExtensionRegistry`）、`digest_for()`（`lobe_mask` → 摘要）、`negotiate_digest()`。`parse_capabilities` 对**未知能力名报错**而非当成"已满足"。
  - **ABI（随 v5）**：`GpuMaterialHeader` 加 4 word 摘要 `extensions_{used,required}_{low,high}`（19 基础 word + 4 = **92 B**；原 80 B）。WESL 侧 5 处 `MaterialHeader` / `PrismMaterialHeader` 镜像逐字段同步。顺带修掉一处**真实漂移**：WESL 镜像把字段写作 `active`，而 WGSL 保留 `active`，naga 直接拒绝编译（`use of a reserved word`）——统一为 `is_active`（Rust ABI 字段同步改名，行布局不变）。
  - **单一真相源的门禁**：新增 `pkg/prism_render_material/tests/pcm_parity.rs`——内置目录（`prism_material_pcm::builtin`）与 schema 派生表**双向**逐行比对（槽位 / `uid` / `kind` / 命名空间 / 稳定级 / `requires_caps`），并断言 `KHR` 瓣**永不**声明能力需求（否则 `OpenPBR` 就不再"到处都能跑"）。另修掉内置目录里 `npr_face` 的 `uid` 用了自带拼写（`org.prism.lobe.face`）而不是 schema 的不可变身份 `studio.prism.face_shadow` 的漂移——identity 不因改名而改写（§5.4）。
  - **诚实边界**：今天**没有任何**注册瓣声明能力需求（全部 pure ALU + 标准绑定），所以协商机制由合成 registry 用例（required 缺失 ⇒ 硬错；used-only 缺失 ⇒ 忽略并报告）+ 上述平价门禁覆盖，不往真实表里塞假需求。
  - 门禁：`prism_material_schema` **13**、`prism_material_pcm` **15**、`prism_render_material` **833 + 2 + 1 + 6 + 3(pcm_parity)**、`--features bevy` **830**、`prism_render_scene --lib` **1602**（WESL 头镜像全 specialization 编译+链接）、`prism_render_shading --lib` **3333**；真机 GPU 侧 `prism_render_material_gpu` 越沙盒复验。

- **P1-h 第二片（收官）：九类 kind 全部迁入 + 类型化 hook ABI + 能量策略 + 摘要槽的"读写分离"**（§5.2 / §5.4 / §17.2）
  - **hook ABI 数据化（§5.4）**：新增 `pkg/prism_material_pcm/src/hooks.rs`——`Kind::hooks()` 把"每类 kind 有类型化 hook 签名"从文档句子变成可枚举的表：`lobe` = `unpack`/`classify`(bake) + `sample`/`respond`(runtime)，`channel` = `declare`(bake) + `apply`(runtime)，`response_mode` = `class_entry`(bake) + `respond`(runtime)，`transfer` = `remap`，`cache_aux` = `produce`，`provider` = `produce_page`，`downgrade` = `plan`，`author_node` = `evaluate`，`composite` = `record`。每个 hook 带 `Stage`（bake/runtime）与**由 stage 推导**的 `Twin` 义务：runtime hook 必须过 §11 双线对拍（`ByteCompared`），bake hook 天然免除（`NotRequired`，即 §5.4.1 的离线例外）——于是"哪些 hook 欠一份 CPU/WESL 对拍"是可机检事实而非靠人记。`Kind::touches_class_table()` 把 §5.2 的**唯一**热路径结构改动（response-mode 的 class 表注册化，P2-j）收敛成一个可断言的谓词。
  - **摘要槽的"读写分离"（§5.2 深化）**：64 槽摘要（4 命名空间 × 16）是**唯一**能让 per-material 事实零分发抵达运行时的地址空间，因此稀缺。本轮把"每个 manifest 都必须钉 `registry_slot`"深化为**只给运行时真会读的 kind 发地址**：`Kind::header_resident()` ⇒ `lobe`/`channel`/`response_mode`/`cache_aux` 常驻（前两者进 `closure_mask`/动态段，response-mode 是 §5.2 分类输入，cache-aux 是 §14.3 每材质不同的缓存 aux 集）；`transfer`/`provider`/`downgrade`/`author_node`/`composite` 为 **identity-only**（`ExtensionManifest::new_identity_only`，`registry_slot() == None`）——它们按 §5.2 折进烘焙期置换 key 或 pass 图，per-material 位**没有读者**，给它们发地址正是该红线禁止的"无人读的状态"。identity-only 行仍进同一张表、同样参与晋升与能力协商（协商按 `uid`：`ExtensionRegistry::required_caps_of_uids`），只是不占摘要槽。两个方向都被 `validate()` 机检：常驻 kind 缺槽 ⇒ `MissingSlotForHeaderResidentKind`，非常驻 kind 有槽 ⇒ `SlotForIdentityOnlyKind`。
  - **为什么必须这么做（实测动机）**：内置目录如今 22 行（7 KHR 瓣 + 15 PRISM 行）。若九类一律占槽，Prism 区（16..32，16 槽）会在**加满第一版目录时就剩 0 余量**，下一个本体扩展直接 `PoolExhausted`；identity-only 之后只占 10 槽，留有余量。另修一处分配器隐患：`register()` 现在把区域的 first-fit 游标推过**被钉死的**槽（`cursors` 单调），否则"高槽被 schema 钉死 + 低槽留空"时 first-fit 会把低槽发给新扩展，挤出 schema 已声明的地址。
  - **能量策略（§17.2 落地为 manifest 字段）**：`EnergyPolicy { Coupled, Independent, None }` 进 manifest（§5.4 字段表里的 `energy_policy`），并把 §17.5.2 的**字段级**列轮转为瓣级：`EnergyPolicy::roll_up` = `coupled > independent > none` 的取最大（与字段声明顺序无关，可测）。内置值直接取自 schema 的字段列：`emission` = independent，`npr_face` = none（风格化终结项不带能量参数），其余 7 个物理瓣 = coupled。非 `lobe` 的 kind 声明能量策略会被 `validate()` 拒绝（`EnergyPolicyOutsideLobe`）——预算只是瓣的事。
  - **目录（余下八类的实际迁入）**：`response_mode` 3 行（`stylized` 22 / `unlit` 23 / `custom` 24，与 `Illumination` 的**非默认**变体一一对应；`Lit` 即规范默认响应，故**不**注册为扩展）；`cache_aux` 1 行（`org.prism.cache_aux.surfel` ↔ 对象空间缓存的 `GpuSurfel` 48 B 契约）；`provider` 2 行（`face_shadow_sdf` ↔ `authoring::FACE_SHADOW_SDF_SEMANTIC` + 烘焙 SDF 图集；`measured_brdf` ↔ `prism_render_shading::measured_brdf`，需 `heavy_sampling`）；`transfer` 1 行（`srgb` ↔ IEC 61966-2-1 OETF/EOTF 对）；`downgrade` 1 行（`sample_budget` ↔ §7.2/P1-e 的 `LobeSampleBudget`）；`composite` 1 行（`outline` ↔ §8.5 步骤 6 描边 pass）。`author_node` 当前保留受限实例，不把未实现的完整词汇表伪装成注册能力；已有实例通过 canonical identity/数值 evaluator 门禁，未来扩展仍必须先提供真实语义和门禁，不允许用占位条目占用注册身份。
  - **新门禁**：`pcm_parity.rs` 增 `the_registry_response_modes_mirror_the_illumination_axis`（双向：每个非默认 `Illumination` 有登记行、每个登记行有运行期变体，且 `unlit` 的 view-invariance 与 §14.3 一致）并把"目录行数"从魔数改为**逐 kind 计数**；`prism_material_pcm` 增 residency 双向谓词、能量轮转、identity-only 协商、目录覆盖（含 `author_node` 为空的显式断言）与 Prism 区余量等用例。
  - 门禁：`prism_material_pcm` **27**、`prism_render_material` **848 + 2(header ABI) + 1(schema parity) + 6(codegen freshness) + 4(pcm_parity)**。

- **P1-h 第三片（CR 修复）：identity-only 行可晋升 + 能量策略单源门禁**（§5.2 / §5.4 / §17.2）
  - **真缺陷 1（晋升撒谎）**：`ExtensionRegistry::promote` 先查 `slot_of_uid`，对 identity-only 行返回 `None`，于是一条**已注册**的扩展被报成 `UnknownUid("…")`——诊断撒谎，且烘焙/pass 期 kind（`transfer`/`provider`/`downgrade`/`composite`）**永远无法晋升**。修法：两条身份形态都晋升，常驻行改槽内、identity-only 行**原地重写**（`registry_slot` 仍为 `None`：residency 是 `Kind` 事实，晋升不会悄悄 mint 一个槽）；新增回归 `identity_only_rows_promote_in_place_without_gaining_a_slot`。
  - **真缺陷 2（能量策略漂移洞）**：`builtin_energy_policy` 是**手抄**的瓣级能量列，而"schema 是唯一声明源"的说法此前**没有兑现**——parity 门禁只比了槽位/`uid`/命名空间/稳定级/`requires_caps`，独独漏掉 §17.2 的能量列。修法：让 codegen 生成它——`emit_rust_layout` 新增 `lobe_energy_policy()`（对瓣的**字段级** `energy_policy` 做 `coupled > independent > none` 轮转，与运行期 `EnergyPolicy::roll_up` **同一条规则**），输出 `LobeLayout::energy_policy`（9 行全部有值）；`capability::lobe_registry()` 把它**投影**进桥接 manifest；`pcm_parity` 双向断言内置目录 / schema 桥 / 生成表三者逐行一致（`emission` = independent、`npr_face` = none、其余 7 瓣 = coupled，全部由 schema 推出而非硬编码）。
  - **门禁**：`prism_material_pcm` **28**、`prism_material_schema` **13**（含 codegen freshness 字节对比）、`prism_render_material` **848 + 2(header ABI) + 1(schema parity) + 6(codegen freshness) + 4(pcm_parity)**；`prism-material-codegen -- check` 保持 `up to date (2 products)`。

- **P2-f 第十三片：能量不变量的性能姿态（表清单 + 判据，不拍脑袋换形态）**（§4.5 / §10）
  - 为把白炉能量不变量落到**正确的层次**，引入了 5 张烘表（都是"对**本引擎自己**的瓣做数值积分/重要度采样"得到的，不是照抄参考实现的计算路径）：`EON`（`Ê_ON`/`⟨Ê_ON⟩`）、`GGX albedo E_white`、`介电瓣反照率`、`Schlick bias B`、`Charlie 反照率 E_fuzz`。合计约 765 个 `const f32`，**无 binding、无纹理采样**。
  - **已落地的两处零成本短路**（覆盖绝大多数材质）：① `diffuse_roughness == 0` 时 EON 补偿精确为 0 → 跳过 2 次查表；② `coat_weight == 0` 时 coat 闭包整体惰性 → 跳过 2 次查表。默认材质的逐光源查表从 5 次降到 3 次（其中只有 1 次真正依赖光源）。
  - **形态已用真机实测定版：保留 `const` 表**。`const` 数组被动态索引通常会落到 private/local memory，所以"要不要换成小纹理/缓冲"必须实测而不是拍脑袋。微基准（`albedo_table_gpu_parity.rs::bench_const_table_vs_buffer_table`，每个线程 64 次依赖查表 × 262144 线程 × 8 次取平均，真机 Metal headless adapter）：**`const` 表 5.561 ms/dispatch（3.02 Glookup/s） vs storage buffer 8.255 ms/dispatch（2.03 Glookup/s）——const 表快 ~1.5×**。结论：**保留 const 表**；换纹理/缓冲是**更慢**的方向，除非将来表的规模显著变大（那时再按同一基准复测）。
  - **逐光源去重已落地并实测（commit `23a5f6d64`）**：新增 `PrincipledPre`（`E_white(n·v)` / `E_avg(r)` / `E_dielectric(n·v)` / coat 瓣反照率）与 `evaluate_principled_direct_with`，`resolve.rs` 与 `shading_resolve.wesl` 的逐光源循环改为**每像素构建一次、跨光源复用**（`ms_multiscatter_direct` 也拆出 `_parts` 变体，只保留真正依赖光源的 `E_white(n·l)`）。**真机 A/B 实测：4 光源循环 7.397 ms → 5.767 ms，省 22.0%**（`bench_per_light_hoisting`）。这是纯去重、行为不变——CPU 3333 与 WESL 1602 全绿即为回归证明。
  - **GPU 验证已打通（并修正一处我先前的错误结论）**：我此前报"本沙盒无 GPU adapter"是**错的**——沙盒屏蔽了 Metal 设备访问，**越出沙盒后 GPU 可用**（`prism_render_gpudriven` 18 项、`prism_math_gpu` 42+4 项、`prism_render_material_gpu` 66+1 项全部在真机上通过）。因此本轮新增了**真机对拍门禁** `pkg/prism_render_material_gpu/tests/albedo_table_gpu_parity.rs`：把 `brdf.wesl` / `cloth.wesl` 里**真实的**查表函数（连同表常量，全部从源码文本解析，不复制一份）编译成 compute shader，在 GPU 上跑一张采样网格，与 Rust 用**同一份源码**做的双线性插值对拍。
  - **对拍结果修正了一条长期口径**：CPU 与 GPU 在这些查表上**并非逐位相等**——实测差 **1 ULP**（0.387934 vs 0.38793403），根因是 GPU 可以把 `a + (b−a)·fx` 融合成 FMA 而 CPU 参考不会。所以门禁用 `1e-6` 相对公差（仍能捕捉任何真实的表/插值错误，量级差得很远），并且**本文此前"CPU 金标准与 WESL twin 字节级对拍"的说法在这一类计算上应读作"1 ULP 内"**——这是架构事实（FMA 契约），不是缺陷。

- **P2-f 第十二片：Subsurface 层能量（闭式归一化，零新表）**（§4.5 / §10）
  - 把 subsurface 配置（`subsurface_weight = 1` + 白色 `subsurface_color`）加进白炉门禁后测出 **[0.759, 0.892, 0.961]**（逐通道丢能量）。
  - 根因是**闭式可解**的：`fd_wrap` 的方向反照率是 `E(w) = (1 + 2w)/(1 + w)²`——`w = 0` 时为 1（Lambert），`w = 1` 时降到 0.75。而 `subsurface_radius_scale` 默认 `(1, 0.5, 0.25)` 是**逐通道**的，所以三个通道按各自的 wrap 丢不同的能量：闭式预测 `[0.750, 0.889, 0.960]` **与实测逐通道精确吻合**。
  - 修法：把 wrap 漫反射除以 `E(w)`，回到单位反照率——同时符合规范的 `subsurface_albedo_constraint`（作者给的 `subsurface_color` 就是**观测到的**反照率）。**没有新增任何表**（先按惯例烘了一张背瓣反照率表，发现闭式解足够后把生成器删了，不留死代码）。
  - 代码：`subsurface.rs` + `subsurface.wesl` 双线。
  - 门禁：白炉覆盖 **principled / Cloth / Subsurface 三类，共 10 个配置**，全部 1.00 ± 2%；`prism_render_shading --lib` **3333 通过**、`prism_render_scene --lib` **1602 通过**、`prism_render_material` **826+2+6 通过**。

- **P2-f 第十一片：fuzz 层能量（Cloth class）**（§4.5 / §10）
  - 把 fuzz 配置（`fuzz_weight = 1` + 白色 `fuzz_color`）加进白炉门禁后测出 **1.147**：基础 Cloth class 把 sheen **直接加**在满强度 Lambert 基底上，**没有**规范 `fuzz-layering-approx` 里"基底层要扣掉 `F·E_fuzz`"那一半。
  - 修法：烘 `E_fuzz(µ, r)`（Charlie 瓣的方向反照率，17×9，值域钳到 `[0,1]`——Charlie 在近零粗糙度掠射会过反射），基底乘 `1 − F·E_fuzz`。**烘出的 E_fuzz 与实测瓣反照率吻合**（0.16 vs 0.147），所以不需要再叠加修正项。
  - 代码：`charlie_albedo_table.rs` + `cloth.rs` + `cloth.wesl` 双线；`distribution_charlie` / `visibility_ashikhmin` 提升为 `pub(crate)` 供生成器复用。
  - 按新语义重基线一条测试：`increasing_sheen_grows_the_fuzz_lobe`——layering 下"总量"未必随权重上升（是**再分配**，不是叠加），所以改用 `base_color = 0` **隔离 fuzz 瓣**来断言瓣本身随权重增长，整体能量交给白炉门禁。
  - 门禁：`prism_render_shading --lib` **3333 通过**、`prism_render_scene --lib` **1602 通过**、`prism_render_material` **826+2+6 通过**。

- **P2-f 第十片：coat 能量闭合（精确解，白炉含 coat = 1.00）**（§4.5 / §10）
  - 先测出 coat 配置白炉 **0.72**；排查确认其中一部分是**求积分辨率**（默认 `clearcoat_roughness = 0` 近镜面，均匀网格采不到；粗糙 coat 复测 0.98–1.00），但剩余 **±8% 视角相关误差是真实模型缺陷**（768² 网格证明收敛）。
  - **缺陷**：把瓣**乘** `r_slab/A` 不产生反照率 `r_slab`（比值随光方向变化、瓣又给它加权），两种 `A` 估计分别偏 2.3× 与 6%。
  - **精确构造**：加**零反照率再分配项** `(r_slab − A)·(n·l/π)`（半球积分恰为 `r_slab − A`），使 `lobe + (r_slab − A)·(n·l/π)` 的方向反照率**精确等于 `r_slab`**，与 `A` 精度无关；`A` 用精确 Schlick 分瓣反照率 `F0·E_white + (1−F0)·B`（`B` 表由仓库自己的 `integrate_dfg` 烘出，与 `E_white` 同源）。基底取闭式 `t_slab`，`t_slab + r_slab = 1` 精确成立。
  - 顺带对齐语义：coat 高光 Fresnel 改由 `coat_ior` 驱动（原钉在旧常量 0.04）。
  - 门禁：白炉 **8 配置**（metal×2 / 纯漫反射×2 / 介电界面×2 / translucent / coat）全部 1.00 ± 2%；`prism_render_shading --lib` **3333 通过**、`prism_render_scene --lib` **1602 通过**、`prism_render_material` **826+2+6 通过**。

- **P2-f 第七片：transmission 能量模型（语义 + 能量）**（§4.5 / §10）
  - 白炉门禁加入 translucent base（`transmission_weight = 1` + 白色 tint）后测出 **3.74**，诊断出三处错位：`transmission_weight` 是 slab **统计混合权重**（原实现是**加**在反射基底上）、透射项漏 `1/π`（BRDF 被当成辐射因子，自身反照率 `(1−f)²·π ≈ 2.9`）、只有透射没有 slab 自身反射（掠射丢能量，0.74）。
  - 修法：`base·(1−w) + w·translucent` + `INV_PI` + 光滑双界面 slab 闭式解 `T=(1−f_v)(1−f_l)/(1−f_v f_l)`、`R=f_l+(1−f_l)²f_v/(1−f_v f_l)`（**精确 `R+T=1`**）→ **1.00**。色散随之改走**逐通道折射路径长度** `1/µᵗ`（能量封闭后 `R+T` 与波长无关，色散只能在路径上体现），保持效果可见。
  - 代码：`lighting.rs` + `brdf.wesl` 双线同改；3 个 transmission 测试按新语义重基线。
  - 门禁：`prism_render_shading --lib` **3333 通过**（白炉 7 配置全到 1.00±2%）、`prism_render_scene --lib` **1602 通过**。

- **P2-f 第八片：Prism 私有 FACE 瓣（旧名）改名 `NPR_FACE` / `npr_face`**（§3.5 / §4.5）
  - 该瓣只服务 `Illumination::Stylized` 的 NPR 线；`face` 会被误读成"多边形面/朝向"，`npr_face` 同时表达**归属哪条线**。改名覆盖 lobe `id`、`mask_const`（`PRISM_LOBE_NPR_FACE`）、字段 `npr_face_softness`，共 47 处 / 10 文件，codegen 重新生成。
  - `uid` 保留 `studio.prism.face_shadow`：uid 是不可变身份，改名会破坏已序列化材质的识别（schema 内已注明该取舍）。

- **P2-f 第九片：coat 白炉偏差的精确诊断（含两种被实测否决的改法）**（§4.5）
  - 把 coat 叠加加进白炉门禁后测得 **0.72 @ 掠射**（预期 1）。根因：基底按闭式 slab 透射衰减，而 coat 自身是**单次散射** microfacet 瓣（Fresnel 取 `v·h`），承载不了被透射扣掉的那份反射 `r_slab`。
  - 按"该修就修"试了两种并**实测否决**，不把更差的版本入库：加同款多散射补偿（0.72 → 0.736，仍差 26%，`F0=0.053` 时 Turquin 着色因子仅 ~0.009）、按 `r_slab/(F(v)·E_white)` 重归一化瓣（0.72 → 0.719）。结论（写进代码注释）：需要一个**刻意的 coat 能量设计**（用准确的分瓣反照率把 `r_slab` 按瓣形状分配），不是再加修正项。
  - 门禁范围因此收敛到**已验证**的 7 个配置；coat/fuzz/subsurface 的配置在注释里带测量值列出，不静默略过。

- **P2-f 第六片：白炉门禁 + OpenPBR `EON` 漫反射能量补偿（含一处规范 erratum）**（§4.5 / §10）
  - **门禁**：把规范 §*Testing* 明列的白炉测试做成响应层门禁 `white_furnace_conserves_energy_for_the_specification_configurations`——对每个配置做半球数值积分 `∫f·(n·l)dω`（`furnace_albedo`，分辨率按瓣宽选择；`print_furnace_convergence` 是收敛性诊断：近镜面金属要到 768² 才收敛，故该类配置以有界性为准）。
  - **抓到的真实缺口**：白基底 + `base_diffuse_roughness = 1` 的漫反射只反射 **0.577**——只落了 `FON_brdf`、漏了 `EON_comp` 的互易多次散射补偿，而规范正是为"白炉必须通过"定义它。
  - **实现（不发明拟合）**：新增 `eon_albedo_table.rs`（17×9 `Ê_ON(μ,σ)` + 9 点 `⟨Ê_ON⟩(σ)`）与 `brdf.wesl` 内联镜像；两者都是对规范自己的 `FON_brdf` 方程**数值积分**得到（生成器 `print_eon_table`）。实时侧 `lighting.rs::oren_nayar_energy_compensation`（+ `brdf.wesl` 孪生）插值后按 `EON_comp` 求和，Clearcoat 基底同样接上。`diffuse_roughness == 0` 时 `Ê ≡ 1` ⇒ 补偿精确 0，Lambert 逐位不变（有门禁）。
  - **规范 erratum（已数值验证）**：`ρ_ms` 的 `1/π` 与同段声明的不变量矛盾（按字面白炉只到 0.70），且量纲不一致（`f_comp` 已带 `1/π`）。Prism 去掉该 `1/π`，推导写在 `eon_rho_ms` 文档里，`eon_lobe_passes_the_white_furnace` 钉住。
  - **门禁当场暴露的两处能量偏差已在同轮修掉**：① 金属白炉 1.11 → 1.00（多散射补偿改用烘出来的**视角相关**真实反照率表，替换视角无关的 Karis 解析拟合）；② glossy-diffuse 耦合 1.13 @ 掠射 → 1.00（`1 − F(v·h)` 换成规范语义要求的 `1 − E_dielectric(ωo)`，`E_dielectric` 同样由烘表提供）。
  - 门禁：`prism_render_shading --lib` **3333 通过 + 2 ignored（诊断生成器）**、`prism_render_scene --lib` **1602 通过**（WESL 内联 const 表经编译链接验证）、`prism_render_material` **826+2+6 通过**；touched 文件 clippy 干净。

- **P2-f 第一片：§4.5 约束 1 的「响应层」合规门禁 + 独立 OpenPBR oracle（并修掉一处真实偏差）**（§4.5 / §13）
  - **问题定位**：`openpbr_conformance` 此前只做"参数块投影不动点"，它**根本不碰 BSDF 响应**；而 §4.5 约束 1 要的是"与规范参考实现在定向光/furnace 下一致"。也就是说该约束长期只有结构半，没有响应半——属于"自证式"达标。
  - **做法**：新增 `pkg/prism_render_shading/src/openpbr_reference.rs`（`#[cfg(test)]`，只进测试构建），把规范里基底瓣涉及的公式**逐式独立转写**——`microfacet_brdf_ss` 的 `F·D·G` 分解、`GGX` 的 NDF（含各向异性形式）、Heitz-2014 高度相关 Smith `G2`、`openpbr-anisotropy-formula`、`unmodulated_fresnel`、`modulated_ior`、Walter-2007 精确介电 Fresnel。**与本仓实时 helper 零共享代码**：若复用实时实现，门禁就退化成"代码与自身对比"。
  - **oracle 自检**：`unmodulated_fresnel` 命中规范的 η=1.5 ⇒ 0.04；`modulated_ior` 两端点（ξ=1 恒等、ξ=0 ⇒ η′=1 且全角 F≈0）；精确 Fresnel **明确不等于** Schlick（把"近似 vs 精确"钉成事实）；GGX NDF 数值积分 `∫D·(n·h) dω = 1`（在 `u=cos²θ` 上积，规避 θ 采样的窄脊）；Smith `G2` 有界 + 互易；microfacet BRDF 互易且非负有限。
  - **门禁抓到真实偏差**：实时基底介电 Fresnel 是 **Schlick 近似** + `specular_weight` 线性缩放 `F0`。于是 `specular_weight == 0` 时掠射仍 →1（幽灵边缘），与规范 ξ_s=0 时界面消失（`η′=1 ⇒ F≡0`）冲突。**对 oracle 的最大偏差 0.904**（ior=1.2, weight=0, cos=0.02）。
  - **修复（CPU + WESL 双线）**：`lighting.rs` 新增 `modulated_ior` / `base_dielectric_fresnel_rgb`，`evaluate_principled_direct` 的介电分支改走"规范调制 IOR + 精确 Fresnel + `specular_color` tint"；`brdf.wesl` 加同构的 `brdf_modulated_ior` / `brdf_base_dielectric_fresnel_rgb` 并同改求值路径（`η′=1` 的非界面分支显式返回 0，避免被 `MIN_IOR` 钳出假反射）。金属分支仍走 Schlick（`F_82` 待转写）。
  - 门禁：`cargo test -p prism_render_shading --lib` **3323 通过**（新增 6 条 oracle 自检 + 1 条响应级对拍），`cargo test -p prism_render_scene --lib` **1602 通过**（brdf 的 WESL 编译链接门禁），touched 文件 clippy 干净。
  - **第二片（同轮）金属 `F82-tint`**：oracle 补上规范 §Metal 的四条方程（`F0 = base_weight·base_color`、`F_Schlick`、边缘 `F(μ̄) = specular_color·F_Schlick(μ̄)`、`F82` 修正项、末乘 `specular_weight`），实时侧同步落地 CPU `base_metal_fresnel_rgb` + WESL `brdf_base_metal_fresnel_rgb`（此前实时金属分支是 `base_color` 的**裸 Schlick**：漏了 `base_weight`、漏了掠射 tint、漏了 `specular_weight`）。新增对拍 `base_metal_fresnel_matches_the_openpbr_reference`（3×3×2×8 组参数）与 oracle 自检 `metal_f82_reduces_to_schlick_and_hits_the_edge_tint`（白 tint + 权重 1 必须退化为 Schlick；`F82(μ̄)` 必须精确等于边缘 tint；tint 只能压暗；权重 0 必须归零）。
  - **第三片（同轮）coat 暗化按规范重写**：oracle 补上 §Coat *Darkening* 全套（`E_F` 闭式拟合 + 互易式、`K_r`/`K_s`/`K = lerp(K_s,K_r,r_b)`、`Δ`、`lerp(1,Δ,C·δ)`、`dielectric_roughness_estimate`/`base_roughness_estimate`）；实时 Clearcoat 瓣把启发式 `1 − C·δ·F(μ_o)` 换成规范口径（CPU `clearcoat.rs` + WESL `clearcoat.wesl`，`E_F` 的 `η≥1` 分支拆函数以避开 WESL 的禁递归）。新增门禁 `coat_darkening_matches_the_openpbr_reference`（4 IOR × 5 视角 × 4 `r_b` × 4 `E_b` × 3 `C` × 3 `δ`）与规范定义性质（`δ=0`/`C=0` 恒等、`E_b=1 ⇒ Δ=1`）。**这是刻意的行为变化**：规范口径下 coat 对漫反射基底的暗化明显强于旧启发式，`coat_adds_glint_at_peak` 已按规范语义改为用 `δ=0` 隔离高光。
  - **第四片（同轮）coat 视角相关吸收 + roughening**：oracle 补 `coat_absorption_rgb`（`coat_color^((1/μᵗᵢ+1/μᵗₒ)/2)`，`μᵗ` 走 `refracted_coat_dir`，TIR ⇒ 0）与 `coat_roughened_base_roughness`（`lerp(r_B, min(1, r_B⁴+2r_C⁴)^¼, C)`）。实时 Clearcoat 瓣同步（CPU + WESL），并**修掉 `coat_color` 的方向性错误**：规范说它染**基底**、不染 coat 高光，Prism 之前反着做（`coat_color_tints_only_the_coat_highlight` 这个名字本身就是错的，已改名为 `coat_color_tints_the_base_not_the_highlight`）。新增门禁 `coat_absorption_matches_the_openpbr_reference`（法向 = coat_color 定义、掠射单调更暗、白恒等、TIR ⇒ 0）与 `coat_roughening_matches_the_openpbr_reference`（`C=0`/`r_C=0` 恒等、只增不减）。
  - **第五片（同轮）`specular_ior_ratio` + Clearcoat 基底瓣对齐**：oracle 补 `coat_specular_ior_ratio`（`lerp(n_b, η_bc_fixed, C)`，TIR 修正：`n_c > n_b` 时用 `n_c/n_b`）。实时侧 ① 在 Clearcoat 瓣用该比值驱动基底介电 Fresnel；② 把 Clearcoat 的基底瓣从"Schlick + `dielectric_f0`"换成与 principled 瓣**同一对**函数（精确介电 Fresnel + F82-tint 金属），修掉两瓣之间的双线漂移；WESL 侧同步（`cc_specular_ior_ratio` + 从 `brdf.wesl` 引入两个共享函数——缺 import 由编译门禁当场抓到）。新增门禁 `coat_specular_ior_ratio_matches_the_openpbr_reference`（5×5×5 参数扫 + `C=0` 恒等 + 两个方向的分支 + lerp 形状 + `[1,3]` 界）。
  - **覆盖（门禁自声明，2026-10 更新）**：响应层现覆盖基底**介电**/**金属** Fresnel 支路、**coat**（暗化 / 视角相关吸收 / roughening / `specular_ior_ratio`）、**EON 漫反射能量补偿**、**transmission**（slab 混合 + 闭式 `R+T=1` + 逐通道折射路径色散），以及**白炉能量门禁 7 配置**。`refracted_coat_dir` 是规范给出的**另一条等价近似路径**（与 `specular_ior_ratio` 二选一），Prism 选后者；coat 叠加 / fuzz 叠加 / subsurface 的**能量模型**是下一片（coat 已带 0.72 的实测根因）。
  - 门禁（第五片后）：`prism_render_shading --lib` **3329 通过**、`prism_render_scene --lib` **1602 通过**。

- **P1-f2 OpenPBR 默认值对齐（8 处）+ 顺带修掉一个 CPU/WESL 发射不一致 bug**（§4.4）
  - **动机**：`OpenPBR` 超集的约束 1（纯 OpenPBR 子集字节等价）要求"材质不作者某字段"时也走规范的默认值；机器比对 `parametrization` 表后发现 schema `default` 有 **8 处**偏离（`base_color` 1.0、`specular_roughness` 0.5、`coat_roughness` 0.5、`coat_ior` 1.5、`coat_darkening` 0、`subsurface_color` 白、`emission_luminance` 1、`emission_color` 黑）。
  - **落地**：把 schema `default`、`GpuSurfaceParameters::default`（`record.rs`）、各 lobe 的 `Default`（`GpuSurfaceCore` / `GpuEmissionLobe` / `GpuClearCoatLobe` / `GpuSubsurfaceLobe` / `GpuThinFilmLobe`，后者此前 `derive(Default)` 给的是 `thin_film_thickness = 0`，与规范 0.5 不符，改为手写）以及 shade-time `SurfaceSample::default`（`lighting.rs`）**全部同步到规范默认值**。`emission_color` 白 × `emission_luminance` 0 = 零辐亮度，与规范同构而不再是 Prism 的私有分解。
  - **顺带发现的真实 bug（本轮修复）**：CPU resolve 桥接只写 `surface.emissive = sampled.emissive`，**漏乘 `emission_luminance`**；而 WESL twin 写的是 `surface.emissive = sampled.emissive * parameters.emission_luminance`。旧默认 `emission_luminance == 1` 把这条不一致完全掩盖（乘 1 无差），新默认 0 让 5 个 resolve 测试当场转红（未打光的像素解析出 `[1,1,1]`）。**这正说明 P1-f2 不只是"改数字"**：它是一次把"默认值掩盖的语义错误"翻出来的对拍。已按 WESL 口径修正 `resolve.rs`，并新增 `resolved_pixel_scales_emission_by_luminance`（直接断言解析后的像素 = `emission_color × emission_luminance`，堵死旧的只测中间量的盲区）。
  - 代码：`pkg/prism_material_schema/schema/surface.toml`、`pkg/prism_material_schema/src/codegen.rs`（中性面 spot-check 改规范默认）、`pkg/prism_render_material/src/{record.rs,surface.rs}`、`pkg/prism_render_shading/src/{lighting.rs,resolve.rs,subsurface.rs}`（后两者是金标准重基线与新回归测试）。
  - 门禁：`cargo test -p prism_render_shading --lib` **3316 通过**（新增 1 条），`cargo test -p prism_render_scene --lib` **1602 通过**，`cargo test -p prism_render_material` **826+2+6**、`--features bevy` **829+2+6**，`cargo test -p prism_material_schema` **13 通过**，`cargo test -p prism_render_visibility` **122 通过**；`prism-material-codegen write` 后生成物符合预期（中性面按新默认更新）。

- **P1-f 规范对齐：`specular_roughness_anisotropy` 伸长公式落地（规范 `openpbr-anisotropy-formula`）**（§4.4）
  - 规范定义（`index.html` 的 equation `openpbr-anisotropy-formula`，`reference/open_pbr_surface.mtlx` 的 `open_pbr_anisotropy` 节点）：`α_t = r²·sqrt(2 / (1 + (1 − a)²))`、`α_b = (1 − a)·α_t`，其中 `a = specular_roughness_anisotropy ∈ [0,1]`、`r` 是 `specular_roughness`。此前 Prism 用的是 Disney/Burley 的 `aspect = sqrt(1 − 0.9a)`、`α_t = α/aspect`、`α_b = α·aspect`——**只在 `a == 0` 与规范重合**，`a > 0` 的伸长量完全不同（例如 `a = 0.8`：规范给 `α_t/α = sqrt(2/1.04) ≈ 1.387`，旧映射给 `1/sqrt(0.28) ≈ 1.890`）。
  - **实现**：新增 `lighting.rs::openpbr_anisotropy_to_alpha(alpha, a)` 作为唯一映射点，base specular（`evaluate_principled_direct`）与 clearcoat（`clearcoat.rs`）共用；WESL 侧在 `brdf.wesl` / `clearcoat.wesl` 内联同一公式（逐位孪生）。`a == 0` 时 `sqrt(2/2) == 1` 精确成立，两轴塌回 `α`，各向异性 `D`/`V` **逐位**退化为各向同性配对；`α_b` 在 `a == 1` 处被 `MIN_ANISOTROPIC_ALPHA` 兜住，不会退化成完美镜面（奇异 NDF）。`anisotropy_rotation` 仍是 Prism 扩展（规范方向来自 `geometry_tangent`）。
  - 代码：`pkg/prism_render_shading/src/lighting.rs`（新映射 + 注释 + `SurfaceSample.anisotropy` 文档改 `[0,1]`）、`pkg/prism_render_shading/src/clearcoat.rs`（改用共享映射）、`pkg/prism_render_scene/src/shaders/brdf.wesl`、`pkg/prism_render_scene/src/shaders/clearcoat.wesl`。
  - 门禁：`cargo test -p prism_render_shading --lib` **3315 通过**（新增 `openpbr_anisotropy_mapping_matches_the_specification_formula`：把公式独立展开逐位对拍 35 组 `(α, a)`，并钉住 `a==0` 精确塌回、`a==1` 触底、越界钳制），`cargo test -p prism_render_scene --lib` **1602 通过**（brdf / clearcoat / shading_resolve / water 四条 WESL 编译链接门禁）。
  - **未动 `gi::anisotropy::remap`**：那是 GI 侧的独立 clean-room 参考（自证 Burley/Disney 映射，有自己的 `AnisotropicGgxParams` 与 ndf/sample oracle），**不在 OpenPBR 运行时 über 的着色路径上**（全仓无调用点），故保留其 Disney 口径并在模块文档里注明；OpenPBR 一致性以本项新映射为准。

- **P1-f 规范对齐：`geometry_thin_walled` 标识符对齐（最后一处"名不符实"的规范字段）**（§4.4）
  - 用 `parametrization.md.html` 的 41 个规范 identifier 对 schema `name` 做了一次机器比对（脚本逐项 `in` 检查，非人工目测）：**37 个材质参数全部逐字命中，0 缺失**；其余 4 个（`geometry_normal` / `geometry_tangent` / `geometry_coat_normal` / `geometry_coat_tangent`）在规范里就是 **shade-time 输入**（默认"未扰动法线/切线"），不是材质参数，Prism 侧对应 `ShadingFrame.{normal,tangent}` 与 `SurfaceSample.{coat_normal,coat_tangent}`。
  - 比对发现的唯一残留：schema `name` 还是 `thin_walled`（规范 identifier 是 `geometry_thin_walled`）。本轮按同一 `surface_field` 模式改名：`name = "geometry_thin_walled"` + `surface_field = "thin_walled"`，**生成物逐字节不变**（`material_unpack.wesl` / `surface_layout.rs` 无 diff）。
  - 代码：`pkg/prism_material_schema/schema/surface.toml`、`pkg/prism_render_material/tests/schema_parity.rs`（`authored_components` 一条臂）、本文 §4.4 该行。
  - 门禁：`cargo test -p prism_material_schema` **13 通过**、`cargo test -p prism_render_material --test schema_parity` **6 通过**；`prism-material-codegen write` 后生成物无 diff。

- **P1-f 规范对齐：`transmission_depth` 行为落地（规范长度语义 + `depth==0` 非物理 tint）**（§4.4）
  - 规范定义（`parametrization.md.html` / `reference/open_pbr_surface.mtlx`）：`transmission_depth` 是光线在透明基体内**走到恰好等于 `transmission_color`** 的距离（Beer 定律），`depth == 0` 时 `transmission_color` 退化为**非物理 tint**。此前 Prism 把该值当光学深度**指数**（`slab_color^thickness`），`0` 表示"无吸收"、透射白色——与规范相反。
  - **实现（CPU golden 与 WESL twin 双线同时改）**：实时瓣没有场景单位路径，故**显式约定路径 = 1 场景单位**，透射率 `T = slab_color^(1/depth)`；`depth == 1` 在单位路径上恰好给出 authored tint（= 规范的"走到该距离即恰好变色"），`depth` 越大同一单位路径吸收越少，`depth -> 0` 趋于全黑，`depth == 0` 走规范的**非物理 tint** 分支（直接取 `transmission_color`）。`thin_walled` 的单界面路径不变（不参与体积衰减）。
  - 代码：`pkg/prism_render_shading/src/lighting.rs::evaluate_principled_direct`（transmission 块 + `SurfaceSample.thickness` 文档写明"这是 `transmission_depth` 的长度语义"）+ `pkg/prism_render_scene/src/shaders/brdf.wesl`（`prism_direct` 的同一块；局部量改名 `t_depth`，因为 `depth` 是 WGSL 保留字）。
  - 门禁：`cargo test -p prism_render_shading --lib` **3314 通过**（新增 2 条：`transmission_depth_zero_applies_the_authored_tint`（在 `base_weight=specular_weight=0` 隔离下，零深红 tint 不泄漏绿/蓝）、`transmission_depth_one_reaches_the_tint_exactly`（`depth` 4 > 1 > 0.25 单调）），`cargo test -p prism_render_scene --lib` **1602 通过**（含 brdf/shading_resolve/water 三条 WESL 编译链接门禁——第一版用 `if` 表达式与 `depth` 局部名被它当场抓出，改成 `var` + `if` 语句 + `t_depth` 后通过）。
  - **共享口径已文档化**：shade-time 的同一个标量被 `subsurface.wesl` / `cloth_advanced.wesl` 当归一化 `[0,1]` 光学厚度复用。三者属于**互斥的 shading class**（透射玻璃 / 次表面 / 高级织物），一份材质最多驱动其中一条路径，且 `transmission == 0` 时透射瓣整体惰性，所以两种读法不会在同一材质上冲突；该约定写在 `SurfaceSample.thickness` 的文档注释里。

- **P1-f 规范对齐：`specular_roughness_anisotropy` / `transmission_depth` 标识符对齐规范**（§4.4）
  - 依据 `AcademySoftwareFoundation/OpenPBR` 的 `parametrization.md.html`（v1.1.1 全参数表，逐行比对，非自证）复核后，确认**瓣集合本身已齐全**（base 4 / specular 5 / transmission 7 / subsurface 5 / coat 6 / fuzz 3 / emission 2 / thin-film 3 / geometry 6，共 **41** 个规范参数全部有对应物），缺口只剩**标识符**与**两处行为语义**。本轮先清掉标识符：
    - `anisotropy` → **`specular_roughness_anisotropy`**（schema `name`）；
    - `thickness` → **`transmission_depth`**（schema `name`）。
  - **零字长 / 零生成物变化**：两者都通过 schema 新增的 `surface_field` 覆盖保留了解码后 fat 结构里的历史短名（`anisotropy` / `thickness`），所以 `GpuAnisotropyLobe` / `GpuTransmissionLobe` 字段布局不变、生成的 `material_unpack.wesl` 与 `surface_layout.rs` **逐字节不变**（`codegen_freshness` 保持绿）。这是把 `surface_field`（原本用于 face 瓣的 `softness`→`face_softness` 命名空间化）推广为"规范标识符 ↔ Prism 内部短名"的解耦点。
  - 代码：`pkg/prism_material_schema/schema/surface.toml`（2 处 `name` + `surface_field` + 语义注释）、`pkg/prism_render_material/tests/schema_parity.rs`（`authored_components` 的两条 match 臂改到规范名）、本文 §4.4 对账表与结论段。
  - 门禁：`cargo test -p prism_material_schema` **13 通过**、`cargo test -p prism_render_material --test schema_parity` **6 通过**；`prism-material-codegen write` 后 `material_unpack.wesl` / `surface_layout.rs` 无 diff。
  - **该轮后续已全部完成**：① `specular_roughness_anisotropy` 的 GGX 伸长公式 → 见上面的 `openpbr-anisotropy-formula` 条目；② 默认值偏差（机器比对为 **8** 处）→ 见上面的 **P1-f2** 条目。至此 §4.4 对账表**全绿**，唯一仍在的是 §4.5 约束 1 的**响应级**对拍（`P2-f`）。

- **P1-f 规范对齐：ABI 字段名统一到 OpenPBR 规范名**（§4.4）
  - 把 11 处"同义不同名"的 ABI 字段改成规范标识符，这是"纯 OpenPBR 子集字节等价"的最后一道命名门槛：
    `metallic→base_metalness`、`diffuse_roughness→base_diffuse_roughness`、`perceptual_roughness→specular_roughness`、`clearcoat→coat_weight`、`clearcoat_roughness→coat_roughness`、`sheen→fuzz_weight`、`subsurface→subsurface_weight`、`transmission→transmission_weight`、`emissive→emission_color`、`dispersion→transmission_dispersion_scale`、`scatter_anisotropy→subsurface_scatter_anisotropy`。
  - 作用域严格限定在**ABI 层**（schema 字段名、`GpuSurfaceCore`/各 lobe 结构体、fat `GpuSurfaceParameters`、生成的 `material_unpack.wesl`、`material.wesl` 的 `PrismSurfaceParameters`、`shading_resolve.wesl`/`material_sample.wesl` 的 `parameters.*` 读取、CPU 桥接 `resolve.rs`、OpenPBR 导入器）。着色期结构 `SurfaceSample` 与各 lobe 内部变量保留 Prism 名（它们是渲染内部词汇，不是 ABI），避免无意义的全仓翻搅。
  - **零行为变化**：纯改名，不含语义或默认值改动；导入器只是换了目标字段名（Bevy 侧字段名不变）。`SURFACE_LOBE_WORDS_BY_SLOT`/`SURFACE_MAX_WORDS`/fat 结构尺寸全部不变。
  - 门禁：`cargo test -p prism_render_material -p prism_material_schema`（**13 + 826 + 6 + 2**）、`-p prism_render_material --features bevy`（**829**）、`cargo test -p prism_render_shading --lib`（**3312**）、`cargo test -p prism_render_scene --lib`（**1602**，shader link 48）；touched 文件 clippy 干净。
  - 结果：对账表里除两处语义 + 若干**刻意保留的默认值偏差**外，规范字段名已 100% 对齐（结论段已重写）。

- **P1-f 规范对齐：`emission_luminance` / `geometry_opacity` / `geometry_coat_tangent`**（§4.4）
  - **`emission_luminance`（nits）**：新增到 emission 瓣（4→8 字）。规范语义是 `radiance = emission_color × emission_luminance`——桥接处（CPU `resolve.rs` / WESL `shading_resolve.wesl`）都按乘积求值；导入器把 Bevy 的单色 `emissive` **分解**成归一化 color + 最大通道 luminance，**乘积逐位保持**（新增测试钉住 2/1/0.5 的分解）。Prism 默认 luminance = 1（规范默认 0）是为了让"只写了裸 radiance 在 `emissive` 里的旧材质"外观不变；纯规范材质两边都写、语义一致。
  - **`geometry_opacity` 成为独立字段**：复用一个 core 填充字（core 仍 20 字），默认 1.0 恒等。它现在真正**被消费**：`opaque.wesl` 与 `transparent.wesl` 把覆盖率乘进 alpha（`base_color.a × geometry_opacity`），而不是像之前那样蹭 `base_color.a`。
  - **`geometry_coat_tangent`**：`geometry_normal/tangent` 与 `geometry_coat_normal` 本来就是**着色期输入**（`ShadingFrame.normal/tangent`、`SurfaceSample.coat_normal`），不是材质参数字段；本轮把缺的 `coat_tangent` 补成 shade-time 字段（零向量 = 继承基础帧切线，恒等），并让 coat 的各向异性轴真正用它。
  - 代码：schema emission 瓣 4→8 字、core `_pad1`→`geometry_opacity`；`GpuEmissionLobe` / `GpuSurfaceCore` / fat `GpuSurfaceParameters`（304→**320** B，16 对齐）；`SURFACE_MAX_WORDS` 92→96；regenerated `material_unpack.wesl`；shade-time `SurfaceSample`（`geometry_opacity` / `coat_tangent`）+ 桥接；BSDF/alpha 消费端 `opaque.wesl` / `transparent.wesl` / `clearcoat.rs` / `clearcoat.wesl`；导入器 emission 分解。
  - 门禁：`cargo test -p prism_render_material --features bevy` **829 通过**（含 emission 分解保真）、`cargo test -p prism_render_shading --lib` **3312 通过**（含 emission×luminance 与 opacity 桥接测试）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48）、`cargo test -p prism_material_schema` 13、默认特性 material 826+6+2 全绿。

- **P1-f 规范对齐：`thin_film` 成为 ABI 瓣 + 位区隔离真正落地**（§4.4 / §4.5 约束 2）
  - **thin_film 整瓣落地**：新增 `thin_film` 瓣（KHR 命名空间，uid `org.khronos.openpbr.thin_film`，4 字），含规范的三个参数 `thin_film_weight` / `thin_film_thickness`（**单位 µm**，规范默认 0.5）/ `thin_film_ior`（规范默认 1.4）。它接到 P2-d 已落地的 Airy 薄膜 BSDF：`resolve.rs` 与 `shading_resolve.wesl` 把瓣映射到 shade-time `iridescence*`，并做 **µm→nm** 换算；`weight = 0`（默认）时整个项惰性。新增桥接测试钉住这条映射（含 0.35µm → 350nm、以及默认惰性）。
  - **位区隔离（§4.5 约束 2）落地**：为了让 `thin_film` 占 KHR 的低位段，**NPR_FACE 从 bit 6 迁到 bit 16**，于是 `LobeMask` 变成文档要求的**双密集段**——KHR 占 `0..6`、扩展从 `EXTENSION_SLOT_BASE = 16` 起。schema 验证器**强制**这条布局（非双段即 `NonContiguousRegistrySlots`），所以"规范瓣只增低位段、私有瓣只增高位段、永不撞车"成了校验期事实。连带：`LobeMask::all()` 由 `(1 << COUNT) - 1` 改为**已定义位的 OR**（稀疏位段下前者会把未定义位也算进来）；生成物 `SURFACE_LOBE_WORDS_BY_SLOT` 变为按 slot 的 `[usize; 17]`（中段留 0）。
  - 代码：schema（新瓣 + NPR_FACE 槽位迁移 + 双段验证器 + `EXTENSION_SLOT_BASE`）、codegen（按 slot 跨度的字长表）、`surface.rs`（`THIN_FILM`/`NPR_FACE` 位、区域常量、`all()`、`GpuThinFilmLobe` 与 `SurfaceParameterBlock` 全链 pack/unpack）、fat `GpuSurfaceParameters`（288→**304** B，16 对齐）、`SURFACE_MAX_WORDS` 88→92；regenerated `material_unpack.wesl`；CPU + WESL 双线。
  - 门禁：`cargo test -p prism_material_schema --lib` **13 通过**（含双段布局验证与新的槽位顺序 `[0,1,2,3,4,5,6,16]`）、`cargo test -p prism_render_material` **826+6+2 全绿**、`cargo test -p prism_render_shading --lib` **3311 通过**（新增桥接测试）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48）。

- **P1-f 规范对齐：`transmission_scatter` 改为规范要求的 color3**（§4.4）
  - 规范里 `transmission_scatter` 是 **color3**（逐通道再散射比例），我此前实现成了 `f32`。本轮按规范改成 color3，并让**每个通道独立**参与再散射：`T_c = beer_c + phase · scatter_c · (1 − beer_c)`。
  - 默认 `(0,0,0)` 与规范一致，即**纯 Beer-Lambert 吸收**（既有行为逐位不变）。
  - 字长几乎免费：color3 占 4 字，正好吃掉该瓣原本的 3 个尾 pad，**transmission 瓣仍 16 字、`SURFACE_MAX_WORDS` 仍 88**；只有 fat 结构 +1 尾 pad（272→**288** B，仍 16 字节对齐）。
  - 门禁：`cargo test -p prism_render_shading --lib` **3310 通过**、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48）、`prism_material_schema` 13、`prism_render_material` 826+6+2 全绿。

- **P1-f 规范对齐：`subsurface_radius` 拆回 float + 新增 `subsurface_radius_scale`(color3)**（§4.4）
  - 问题：我此前把规范的两个**独立参数** `subsurface_radius`(float, length) 与 `subsurface_radius_scale`(color3) 揉成了一个 `vec4`，既不是规范的任何一个。本轮按规范拆开：
    - `subsurface_radius`：**float**，默认 1（规范默认），作为标量散射半径；本实时瓣无场景距离尺度，故按**相对**值使用（沿用既有口径，文档写明）。
    - `subsurface_radius_scale`：**color3（vec4 承载，w 未用）**，默认 `(1.0, 0.5, 0.25)` —— **规范默认值**，即物理上典型的红光自由程更长。
  - 每通道散射范围 = `subsurface_radius × subsurface_radius_scale[c]`；标量半径整体缩放所有通道（`radius = 0` 时逐通道归零，已有测试钉住）。
  - **行为变化（规范默认所致，已记录）**：规范默认的 per-channel scale 让默认次表面呈现"红>绿>蓝"的渗出（皮肤/大理石那种），此前 Prism 默认是各向同性白。这是**对齐规范默认值**，不是回归。
  - 代码：schema subsurface 瓣字段重排（`subsurface_radius` 由 vec4f 改 f32、新增 `subsurface_radius_scale` vec4f），**瓣字长仍 16、`SURFACE_MAX_WORDS` 仍 88、fat 结构仍 272 B**；`GpuSubsurfaceLobe`（字段顺序与 pack_slot 严格一致——`bytemuck` 直读，顺序错即解包错位）与 fat 结构同步；regenerated `material_unpack.wesl`；shade-time `SurfaceSample`（`f32` + `[f32;3]`）+ 桥接；BSDF 双线 `subsurface.rs` / `subsurface.wesl`。
  - 门禁：`cargo test -p prism_render_shading --lib` **3310 通过**（新增：规范默认 split 给出红>绿>蓝、`radius = 0` 逐通道归零）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48）、`prism_material_schema` 13、`prism_render_material` 826+6+2 全绿。

- **P1-f 规范对账修正 + 首批规范缺口补齐（`transmission_scatter_anisotropy` / `transmission_dispersion_abbe_number`）**
  - **对账修正**：§4.4 的表此前是我手写的近似（把 `subsurface_radius` 记成 vec3、漏 `subsurface_radius_scale`、把 `transmission_scatter` 当 f32），据此得出的"九组补齐"是自证式的。现已改为**逐参数**对照 `AcademySoftwareFoundation/OpenPBR` 的 `parametrization` 表（v1.1.1；该版相对 1.1 只有说明性修改、无新增参数），并明确"纯 OpenPBR 子集"的判定以该表为准。
  - **本轮补齐的两个规范参数**：
    - `transmission_scatter_anisotropy` ∈ [-1,1]（默认 0）：给透射的 in-scatter 加 Henyey-Greenstein 相位（复用 `gi::translucency::foliage::forward_phase`，并用 `g=0` 的相位**归一化**，所以 0 逐位复现各向同性）。
    - `transmission_dispersion_abbe_number`（默认 20）：**把之前那个我自造的"0.05 通道展开"常量换成规范定义的 Abbe 色散**——由 `V_d = (n_d−1)/(n_F−n_C)` 与 `1/λ` 线性色散推出 RGB 主波长（630/532/465nm，复用 `thin_film::RGB_WAVELENGTHS_NM`）的逐通道折射率，红比 d 线低、蓝更高；整体仍由 `transmission_dispersion_scale`（原 `dispersion`）缩放，`scale=0` 逐位无彩。
  - 代码：schema transmission 瓣 12→16 字（两字段 + 2 pad）；`GpuTransmissionLobe` / fat `GpuSurfaceParameters`（256→**272** B，仍 16 字节对齐）；`SURFACE_MAX_WORDS` 84→88；regenerated `material_unpack.wesl`；shade-time `SurfaceSample` + 桥接；BSDF 双线 `lighting.rs`（新增 `abbe_relative_offset` / `dispersive_ior` / `MIN_ABBE_NUMBER`）与 `brdf.wesl`（同式 + `vc_forward_phase`）。
  - 门禁：`cargo test -p prism_render_shading --lib` **3309 通过**（新增：Abbe 给出红<绿<蓝、scale=0 逐位无彩、Abbe 越小色散越强；scatter 各向异性后向强于前向）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48）、`prism_material_schema` 13、`prism_render_material` 826+6+2 全绿。
  - **仍缺**（按上表）：`transmission_scatter` 改 color3、`subsurface_radius` 拆成 float + `subsurface_radius_scale`(color3)、`emission_luminance`、thin-film ABI 瓣、`geometry_*` 向量字段与独立 `geometry_opacity`，以及命名/默认值对齐。

- **P1-f（最后一项）删 `lower_standard_material`：外部材质统一走 OpenPBR Surface 导入器**（§4.4）
  - 范围：把原来那个"逐格式 1:1 翻译"的 `lower_standard_material` 拆成一个**单一格式适配层** + 一个**格式无关的打包层**，并删除旧函数：
    - `import_openpbr_surface(&StandardMaterial, alpha_cutoff) -> GpuSurfaceParameters`：唯一一步"外部格式 → 规范 OpenPBR Surface 参数块"的映射（Bevy/glTF/`KHR_*` 今天，MaterialX / USD 未来共用同一出口）。它现在是**公开、可单测**的边界。
    - `import_standard_material(handle, revision, material, textures) -> MaterialRecord`：只做格式无关的包装（render class / features / closure mask / 纹理行 / Illumination 轴），不再内联任何字段翻译。
  - 效果：`prism_render_material::lower_standard_material` 已从公共 API 与全部调用点消失（调用点只剩 `material/runtime.rs` 与测试，均已改为导入器命名）；新增的面具测试直接钉住**导入器的 F0 保真**——`reflectance = 0.5 → specular_ior = 1.5 → F0 = 0.04`、`reflectance = 0 → ior = 1.0 → F0 = 0`、`reflectance = 1 → F0 = 0.16`（I 反解在 `[1,3]` 内闭合）。
  - 门禁：`cargo test -p prism_render_material --features bevy` **828 通过**（含新导入器用例）、`cargo check -p prism_render_scene` 干净（调用点改名后编译通过）、`cargo test -p prism_render_scene --lib` **1602 通过**、`cargo test -p prism_render_material`（默认特性）826+6+2 全绿。
  - 结果：**P1-f 全项完成**——九组 OpenPBR 字段补齐 + 外部材质统一导入路径。

- **P1-f（收尾）`coat_darkening` / `scatter_anisotropy` / `transmission_scatter` 三项全部落地**（§4.4 / §17.2）
  - 这三项此前被我以"公式不确定/需建模"为由记为待办；本轮按"该实现就实现、该接入就接入"全部做完，且**三项默认都是严格恒等**，既有材质零变化：
    - **`coat_darkening` ∈ [0,1]**（clearcoat 瓣，slot 12）：coat/air 界面**内反射**被困在 coat 内而损失，使 base 变暗；被困比例取该界面在视线角下的 Fresnel，乘 `coat_darkening` 与 coat 权重。`0.0` 逐位恒等（Prism 默认 0，OpenPBR 规范默认 1——这个差异在 schema 注释与文档都写明）。依据：P2-h 注记里承诺的 Weidlich–Wilkie 界面项。
    - **`scatter_anisotropy` ∈ [-1,1]**（subsurface 瓣，slot 12）：前向 (+) 锐化、后向 (-) 展宽次表面背透射瓣，方式是**缩放**历史常量 `SSS_POWER`（`power = SSS_POWER·(1+g)`，下限钳位）。`0.0` 逐位复现旧瓣（这正是之前不敢硬套"HG 默认 0"的原因——缩放而非替换）。
    - **`transmission_scatter` ∈ [0,1]**（transmission 瓣，slot 8）：吸收掉的那部分能量**各向同性地再散射**而不是丢失，`T_eff = T + s·(1−T)`，使 slab 朝自身颜色变亮。`0.0` 是纯 Beer-Lambert（逐位恒等）。
  - 代码：schema clearcoat/subsurface 瓣 12→16 字、transmission 瓣 8→12 字（各含新字段 + 尾 pad）；`SURFACE_LOBES` 每瓣字长 → `[4,16,4,8,16,12,4]`、`SURFACE_MAX_WORDS` 72→84；`Gpu{ClearCoat,Subsurface,Transmission}Lobe` 与 fat `GpuSurfaceParameters`（240→256 B，仍 16 字节对齐）；regenerated `material_unpack.wesl`；shade-time `SurfaceSample`（CPU + WESL）+ 桥接；BSDF 双线 `clearcoat.rs`/`clearcoat.wesl`、`subsurface.rs`/`subsurface.wesl`、`lighting.rs`/`brdf.wesl`；水栅格面写中性默认。
  - 门禁：`cargo test -p prism_render_shading --lib` **3307 通过**（新增：coat_darkening 压暗 base 且无 coat 时恒等、scatter_anisotropy 前向<各向同性<后向、transmission_scatter 提亮 slab）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48）、`cargo test -p prism_material_schema` 13 通过（绝对偏移门禁：transmission 基址 60→68、IOR 70）、`cargo test -p prism_render_material` 826+6+2 全绿、`--features bevy` 编译干净；touched 文件 clippy 无告警。
  - 结果：**§4.4 的九组 OpenPBR 字段全部补齐**（base / specular / coat / fuzz / subsurface / transmission / emission / thin_film(P2-d) / geometry / NPR_FACE）。

- **P1-f（subsurface 组）OpenPBR `subsurface_color` + `subsurface_radius` 落地**（§4.4 / §17.2）
  - 范围：给 subsurface 瓣补 `OpenPBR` subsurface 组的颜色与半径——`subsurface_color` 给散射光（wrap 漫反射 + 背透射）逐通道着色；`subsurface_radius`（RGB）按通道缩放 wrap 宽度，于是**红光能比蓝光更深地越过明暗分界**（皮肤那种经典红边）。两项默认都是白（恒等），既有材质逐位不变。
  - **口径说明（诚实标注）**：OpenPBR 的 `subsurface_radius` 是**场景单位的平均自由程**，而 Prism 这个实时瓣本身没有距离尺度（wrap 宽度是无量纲的）。因此这里把它解释为**相对的逐通道散射范围**（白 = 1.0 = 历史的无彩分界行为），schema 注释与文档都写明了这一点；真正的"距离 × Burley 扩散剖面"路径需要把 `gi/translucency/diffusion.rs` 的剖面接进渲染路径，属后续工作。
  - 代码：schema subsurface 瓣 4→12 字（新增 `subsurface_color` / `subsurface_radius` 两个 vec4f，w 未用）；`GpuSubsurfaceLobe`（+手写 `Default`：白）与 fat `GpuSurfaceParameters`（192→224 B 仍 16 字节对齐）；`SURFACE_MAX_WORDS` 60→68；regenerated `material_unpack.wesl`；shade-time `SurfaceSample`（CPU + WESL）+ 桥接；BSDF 双线 `subsurface.rs` / `subsurface.wesl`（逐通道 wrap + tint，包含背透射的 tint）；水栅格面显式写中性默认。
  - 门禁：`cargo test -p prism_render_shading --lib` **3303 通过**（新增：红半径比绿/蓝更越过分界、极小半径完全不越过、`subsurface_color` 只做逐通道缩放）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48 通过）、`cargo test -p prism_material_schema` 13 通过（绝对偏移门禁：transmission 基址 52→60、IOR 62）、`cargo test -p prism_render_material` 826+6+2 全绿、`--features bevy` 编译干净；touched 文件 clippy 无告警。
  - **后续已落地**：`subsurface_scatter_anisotropy` 已接成 Henyey-Greenstein 相位（复用 `gi::translucency::foliage::forward_phase`，`g == 0` 精确退化为原来的固定 `SSS_POWER` 常量），默认 `0` 逐位保持既有外观。

- **P1-f（geometry 组）OpenPBR `geometry_thin_walled` 落地**（§4.4 / §17.2）
  - 范围：补上 geometry 组唯一真正缺失的新字段 `thin_walled`——薄壁（开放、单界面）表面在背后没有体积，因此 transmission 瓣应**跳过 Beer-Lambert 深度吸收**，透射不再随 `thickness` 变化。默认 `0.0` 保持实体板路径，故既有材质逐位不变。
  - **零字长代价**：core 20 字里还剩 3 个填充字，`thin_walled` 直接**复用其中一个**（`_pad0`），`SURFACE_CORE_WORDS` 仍是 20、`SURFACE_MAX_WORDS` 仍是 60；fat `GpuSurfaceParameters` 尺寸也保持 192 B。
  - 另外两项经核实**无需新增字段**（这是设计结论而非跳过）：`geometry_opacity` 早已由 `base_color.a` 承担（`opaque.wesl` / `transparent.wesl` 都在读它作 alpha）；`geometry_coat_normal` 就是 coat 组上一轮补的 `coat_normal`（纹理输入，非打包字段）。
  - 代码：schema core `_pad0` → `thin_walled`；`GpuSurfaceCore` / fat 结构同步；regenerated `material_unpack.wesl`；shade-time `SurfaceSample`（CPU + WESL）+ 桥接；transmission 项在 `thin_walled > 0.5` 时把透射率取 1（跳过体积项），CPU `lighting.rs` 与 WESL `brdf.wesl` 逐位孪生；水栅格面显式写 0。
  - 门禁：`cargo test -p prism_render_shading --lib` **3301 通过**（新增：薄壁透射强于实体板、且结果与 `thickness` 无关）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48 通过）、`cargo test -p prism_material_schema` 13 通过、`cargo test -p prism_render_material` 826+6+2 全绿、`--features bevy` 编译干净；touched 文件 clippy 无告警。
  - 结果：**geometry 组补齐**（§4.4 该行转 ✅）。

- **P1-f（transmission 瓣落地：消费三个此前"打包了却没人读"的字段）**（§4.4 / §17.2）
  - 发现：审查每个 ABI 字段的消费者时确认，transmission 瓣的 **`transmission` / `index_of_refraction` / `dispersion` 三个字段全仓库没有任何着色消费者**——unpack 把它们写进 `PrismSurfaceParameters`，之后就没有任何 lobe 读它们（而 §4.4 当时把 transmission 标成"较全"，这是个名不副实的记录）。这与上一轮 `coat_normal` 属同一类：**打包了但没接线**。
  - 落地：按 OpenPBR 的语义把 transmission 当作 **base BSDF 的一个瓣**（不是独立 shading class，和 clearcoat 一样）接进 principled 路径——进入/离开界面的**精确介质 Fresnel**（由 `index_of_refraction` 驱动）分别门控，`thickness` 上做 **Beer-Lambert** 吸收（单位厚度透出 `base_color`），`dispersion` 按通道展开折射率（`ior_c = ior·(1 + 0.05·disp·offset)`）产生色边，整体乘 `transmission` 权重。
  - **零回归**：`transmission` 默认 `0.0`，该项**逐位为 0**，所有既有材质与金标准不变（新测试直接断言"transmission=0 的像素 == 默认像素"）。
  - 复用与去重：Beer-Lambert 复用 `gi::translucency::transmission::transmittance_from_color`（已有测试）；期间把 dielectric Fresnel 从 clearcoat 私有实现**提取为共享** `lighting.rs::fresnel_dielectric` / `brdf.wesl::fresnel_dielectric`，coat 与 transmission 现在共用同一份（去掉了一份重复实现）。
  - 代码：`lighting.rs`（+`fresnel_dielectric` / `MIN_DIELECTRIC_IOR` / `TRANSMISSION_DISPERSION_SPREAD` / `SurfaceSample` 新增 3 字段 + principled 透射项）、`brdf.wesl`（逐位孪生 + `transmittance_pow`）、`clearcoat.rs` / `clearcoat.wesl` 改用共享 Fresnel、`resolve.rs` + `shading_resolve.wesl` 桥接、水栅格面显式写中性默认。**无 ABI 改动**（三个字段本就在 `GpuTransmissionLobe` 里）。
  - 门禁：`cargo test -p prism_render_shading --lib` **3300 通过**（新增：transmission=0 逐位等价、透射随厚度单调下降、无 dispersion 保持无彩、有 dispersion 分离通道）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48 通过，含 brdf/clearcoat/shading_resolve 全链）、`prism_material_schema` 13、`prism_render_material` 826+6+2 全绿；touched 文件 clippy 无告警。
  - **口径与后续**：①`dispersion` 的通道折射率展开幅度（0.05）与 `transmission_depth` 的"单位路径 = 参考长度"都是**显式的作者口径约定**，代码与文档都注明；②`transmission_color` / `transmission_scatter` / `transmission_scatter_anisotropy` / `geometry_thin_walled` / `transmission_depth` **均已落地并消费**（第七片：slab 混合 + 闭式 `R+T=1` + 逐通道折射路径色散）。仍然刻意保留的是：透射项只做**直接光**的 Fresnel + Beer-Lambert 近似，**不做**屏幕空间折射/体散射路径弯曲（那是 GI 折射子系统 `gi::refraction` 的职责，两者是不同管线，不是缺实现）。

- **P1-f（第四个 lobe 组）OpenPBR specular 组：`specular_weight` + `specular_color` + `specular_ior` 端到端落地（取代 `reflectance` 代理）**（§4.4 / §17.2）
  - 范围：把 base 的 dielectric specular 从"`reflectance` 标量代理（`F0 = 0.16·r²`）"换成 `OpenPBR` specular 组的真参数化——`specular_ior` 经**精确** `F0 = ((n−1)/(n+1))²` 驱动界面 Fresnel，`specular_weight` 缩放该瓣，`specular_color` 逐通道 tint（金属仍用 `base_color`）。旧的 `reflectance` 字段从 core **移除**（文档 §4.4 明说它是被取代的代理）。
  - **零回归迁移**：`reflectance = 0.5` 与 `ior = 1.5` 都给出 `F0 ≈ 0.04`（精确公式与旧近似仅差约 1 ulp，测试按 1e-7 容差钉住）。更关键的是 **Bevy/KHR 导入**：`lower_standard_material` 用 `ior = (1+√F0)/(1−√F0)` 把 Bevy 的 `reflectance`（本身就是 `0.16·r²` 的 KHR 口径 F0 重映射）**反解**成 IOR，因此任意作者值的 F0 都被**逐位保留**；Bevy 自己的 `ior` 继续走 transmission 瓣的折射，两者不冲突。水的 `surface_params.y` 用同一反解在 WESL 里映射，水界面 Fresnel 同样不变。
  - 代码：schema core 12→20 字（`reflectance` → `specular_weight`，新增 `specular_color` vec4f + `specular_ior` + 3 pad）；`SURFACE_MAX_WORDS` 52→60；`GpuSurfaceCore` / fat `GpuSurfaceParameters`（`_pad_tail` → `[f32;2]`，176→192 B 仍 16 字节对齐）；**F0 推导集中到 `lighting.rs::dielectric_f0` / `brdf.wesl::dielectric_f0`**，principled / clearcoat / subsurface / water / environment / area-light / shading_resolve 的 ~10 处 `0.16·r²` 全部改走它；regenerated `material_unpack.wesl`；水栅格面从 reflectance 反解 IOR。
  - 门禁：`cargo test -p prism_render_shading --lib` **3297 通过**（新增：默认 ior 复现 0.04、稠密/稀疏界面 F0 单调、weight 线性缩放且 0 归零、`specular_color` 只染该瓣、weight 改变高光）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48 通过，含 brdf/clearcoat/subsurface/water/shading_resolve 全链；材料堆测试的 core 字数断言同步到 20）、`cargo test -p prism_material_schema` 13 通过（绝对偏移门禁：transmission 基址 44→52、IOR 54）、`cargo test -p prism_render_material` 826+6+2 全绿、`--features bevy` 编译干净；touched 文件 clippy 无告警。
  - 结果：**specular 组全部补齐**（§4.4 该行转 ✅）。

- **P1-f（第三个 lobe 组）OpenPBR base 组：`base_weight` + `diffuse_roughness` 端到端落地**（§4.4 / §17.2）
  - 范围：给 über 的 base 层补 `OpenPBR` base 组两项——`base_weight`（缩放整层 base diffuse+specular）与 `diffuse_roughness`（base 漫反射的微观坡度粗糙度，走 EON：Fujii Oren-Nayar 加互易多次散射补偿）。
  - **零字长代价**：core 原本有 2 个填充字（`_pad0`/`_pad1`），本项**原地复用**它们，所以 `SURFACE_CORE_WORDS` 仍是 **12**、`SURFACE_MAX_WORDS` 仍是 52——core 从"12 字含 2 填充"变成"12 字全有效"。这是 §4.4"补字段是加法"在 core 上的第一次实证。
  - **默认即恒等**：`base_weight = 1.0`（乘 1 逐位不变）、`diffuse_roughness = 0.0`（EON 在 σ=0 时补偿精确为零，Fujii 项退化为 Lambert）。既有金标准全部保持。
  - **依据**：实时侧与独立 path-traced oracle 分别实现同一 OpenPBR EON 方程；reference 侧为 `pkg/prism_render_architecture/src/reference_pt/eon.rs`，包含独立 `Ê_ON`/`⟨Ê_ON⟩` 查表、`EON_comp`、cosine sampling/PDF 与白炉门禁。作者侧 `diffuse_roughness ∈ [0,1]` 到 σ(弧度) 的映射取 `σ = rough · π/2`，这是**显式的单位约定**（文档注明），不是物理断言；σ=0 一定是 Lambert。
  - 代码：schema core 两 pad → 两字段（字长不变）；`GpuSurfaceCore` 同步换位、fat `GpuSurfaceParameters` +2 字段（`_pad_tail` 变 `[f32;3]`，144→176 B 仍 16 字节对齐）；regenerated `material_unpack.wesl`；shade-time `SurfaceSample`（CPU + WESL）+ 桥接；BSDF 双线 **principled**（`lighting.rs` / `brdf.wesl`，含逐位孪生的 `oren_nayar_factor`）。
  - 门禁：`cargo test -p prism_render_shading --lib` **3292 通过**（新增：σ=0 在任意几何上恰为 1.0 且全域有限非负、`base_weight = 0` 正好只剩 emissive、掠射下粗糙腔体回射更强）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48）、`cargo test -p prism_material_schema` 13 通过、`cargo test -p prism_render_material` 826+6+2 全绿、`--features bevy` 编译干净；touched 文件 clippy 无告警。
  - 延伸：**Clearcoat 瓣的 base 层也已消费这两项**（见下一条），所以"有 coat 的材质"同样受 `base_weight` / `diffuse_roughness` 控制。Cloth / Subsurface 是各自的 shading class、有自己的 diffuse law（cloth 的 wrap/subsurface、subsurface 的 wrap+back-transmission），不套 V-cavity matte 模型，故不接 `diffuse_roughness`。

- **P1-f（base 组延伸）把 `base_weight` / `diffuse_roughness` 接进 Clearcoat 瓣的 base 层**（§4.4 / §17.2）
  - 范围：上一项只让 **principled über base** 消费 base 组；但车漆/漆木这类"base + coat"材质走的是 Clearcoat shading class，其 base 层当时仍不受 `base_weight`/`diffuse_roughness` 控制。本项把同一对参数接进 Clearcoat 瓣的 base 层：`diffuse_roughness` 走同一个 EON（Fujii Oren-Nayar + `EON_comp`）模型，`base_weight` 同样按 `1.0` 恒等缩放。
  - 代码：`pkg/prism_render_shading/src/clearcoat.rs` 与 `pkg/prism_render_scene/src/shaders/clearcoat.wesl`（后者复用 `brdf.wesl` 的 EON 计算）；实时与 reference 的 `ClearcoatDiffuse` 均按同一 `sigma = rough · π/2` 口径消费。
  - 门禁：`cargo test -p prism_render_shading --lib` **3294 通过**（新增：`base_weight = 0` 且无 coat 时正好只剩 emissive、有 coat 时 coat 高光不受 `base_weight` 影响；掠射下粗糙的**带 coat** base 回射更强）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48）；touched 文件 clippy 无告警。
  - **刻意偏差（模型正确性）**：`base_diffuse_roughness` **不**接进 Cloth / Subsurface——织物与次表面有各自的漫反射律（wrap、wrap + back-transmission），把 V-cavity matte 套上去是**错的模型**，不是缺接。这条偏差在 schema 注释与本文双向注明。

- **P1-f（第二个 lobe 组）OpenPBR fuzz 组：`fuzz_color` + `fuzz_roughness` 端到端落地**（§4.4 / §17.2）
  - 范围：给 `sheen` 瓣补 `OpenPBR` fuzz 组两项——`fuzz_roughness`（fuzz 高光**自身**的宽度）与 `fuzz_color`（逐通道 tint）。顺手修掉一处**假的耦合**：Cloth / ClothAdvanced 之前都拿 base `perceptual_roughness` 当 fuzz 宽度、写死白色 tint，等于"fuzz 永远跟 base 一样糙且只能是白的"，OpenPBR fuzz 的独立参数化根本无从表达。现在 fuzz 宽度只读 `fuzz_roughness`、tint 只读 `fuzz_color`。
  - **行为变化（刻意且已文档化）**：默认值 `fuzz_roughness = 0.5` / 白 `fuzz_color`，与 base 默认 rough 一致，所以"默认材质 + 默认 rough"外观不变；只有 **base rough ≠ 0.5 且 sheen > 0** 的材质其 fuzz 高光宽度会改变——这是把它从"跟 base 联动"修正为 OpenPBR/Bevy 的独立参数，不是回归。新测试 `fuzz_roughness_drives_the_sheen_width_independently` 直接把"Cloth 瓣不再读 base `perceptual_roughness`"钉成不变量。
  - 代码：schema `sheen` 瓣 4→8 字（`fuzz_roughness` + 2 pad + `fuzz_color` vec4f），ABI 仍在 v5；`GpuSheenLobe`（+手写 `Default`：0.5/白）与 fat `GpuSurfaceParameters`（+`fuzz_roughness` + `fuzz_color`，`_pad_tail` 收为 1 word，fat 尺寸 144→160 B 仍 16 字节对齐）；regenerated `material_unpack.wesl`（`array<u32,52>`）/ `surface_layout.rs`（`[4,12,4,8,4,4,4]`）；shade-time `SurfaceSample`（CPU + WESL）与桥接（`resolve.rs` + `shading_resolve.wesl`）；BSDF 双线 **Cloth**（`cloth.rs` / `cloth.wesl`）与 **ClothAdvanced**（`cloth_advanced.rs` / `cloth_advanced.wesl`，其 woven thread 粗糙度仍走 base，只有 sheen 部分改用 fuzz 参数）；水栅格面写中性默认。
  - 门禁：`cargo test -p prism_render_shading --lib` **3289 通过**（新增：fuzz 宽度独立驱动 + base rough 不再泄漏、fuzz_color 只染 sheen）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48 通过，含 ClothAdvanced 的独立编译门禁——它当场抓出了我第一版把 sheen 宽度改错函数的问题）、`cargo test -p prism_material_schema` 13 通过（绝对偏移门禁：transmission 基址 40→44、IOR 46）、`cargo test -p prism_render_material` 826+6+2 全绿；touched 文件 clippy 无告警。
  - 结果：**fuzz 组全部补齐**（§4.4 该行转 ✅）。

- **P1-f（coat 组续）OpenPBR `coat_roughness_anisotropy` 端到端落地**（§4.4 / §17.2）
  - 范围：给 coat 瓣补 `OpenPBR` `coat_roughness_anisotropy ∈ [0,1]`——沿**共享**表面切线系（由 `anisotropy_rotation` 旋转）拉长 coat 高光；伸长轴与 base specular 用同一套 `anisotropic_axes` + Burley `aspect` 拆分。`0` 走**逐位不变**的各向同性老路径（不是"近似相等"，是分支保持）。
  - 代码：schema clearcoat 瓣 8→12 字（`coat_roughness_anisotropy` + 3 尾 pad），`MATERIAL_ABI_VERSION` 已在 5 上（无重复 bump）；`GpuClearCoatLobe` / fat `GpuSurfaceParameters`（尾 pad 收敛为 `_pad_tail: [f32;2]`，fat 尺寸仍 144 B 保持 16 字节对齐）；regenerated `material_unpack.wesl`（`array<u32,48>`）/ `surface_layout.rs`（`SURFACE_LOBE_WORDS_BY_SLOT = [4,12,4,4,4,4,4]`）；shade-time `SurfaceSample`（CPU `lighting.rs` + WESL `brdf.wesl`）与桥接（`resolve.rs` + `shading_resolve.wesl`）；BSDF 双线（CPU `clearcoat.rs` + WESL `clearcoat.wesl`，复用 `distribution_ggx_anisotropic` / `visibility_smith_ggx_anisotropic` / `anisotropic_axes`）；水栅格面显式写 0。
  - 门禁：`cargo test -p prism_render_shading --lib` **3287 通过**（新增 2 条：各向异性改变离峰高光、旋转伸长轴使高光移动）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48 通过）、`cargo test -p prism_material_schema` 13 通过（含更新后的绝对偏移门禁：transmission 基址 40 / IOR 42）、`cargo test -p prism_render_material` 826+6+2 全绿；touched 文件 clippy 无告警。
  - 结果：**coat 组的 `coat_darkening` 已有 CPU/WESL 与 `reference_pt` 局部实现及定向门禁**；尚缺的是实时 GPU 与 path-traced reference 的完整图像级 parity，不再把它记为公式未定或未实现。

- **P1-f（coat 组续）OpenPBR `coat_normal` 接线：修掉一处"采样了却没人用"的死数据**（§4.4 / §17.2）
  - 问题：`material_sample.wesl` 与 `TextureSemantic::ClearCoatNormal` 早就把 clearcoat 法线图解码成 `clearcoat_normal_tangent` / `has_clearcoat_normal`，但**没有任何 BSDF 消费它**——clearcoat 法线图在渲染里完全不起作用。这是一个真实的（非占位式的）缺口。
  - 范围：按 `OpenPBR` 定义，`coat_normal` 是**纹理输入**而非打包字段，故本项**不动 schema/ABI**，只补"消费端"：
    - shade-time `SurfaceSample` 新增 `coat_normal: [f32;3]`（CPU `lighting.rs` + WESL `brdf.wesl`），全零向量为恒等哨兵 = 用基础着色法线；`resolve.rs` 的 CPU 桥接显式写零（CPU 金标准无纹理采样路径）。
    - BSDF 双线（CPU `clearcoat.rs::coat_interface_normal` + WESL `clearcoat_interface_normal`）：coat 瓣的**微表面几何**（`n·h` / D / Smith G / `n·l`）改用 coat 自身法线；**base 层与其 Fresnel 衰减仍用基础法线**（base 界面属于 base），且 coat 法线背光时只把 coat 高光归零、**不**把 base 压黑。
    - 解算侧 `shading_resolve.wesl`：把 `sampled.clearcoat_normal_tangent` 经插值切线基转到世界空间写入 `surface.coat_normal`；无图则留零哨兵。水栅格面显式写零。
  - 依据：vendored 的 Bevy PBR（`crates/bevy_pbr/.../pbr_fragment.wesl` 的 `pbr_input.clearcoat_N`）与 `KHR_materials_clearcoat` 都以 clearcoat 法线作为 coat 层的独立法线输入；本项只取其"coat 有独立法线"这一无歧义语义，未引入参考实现中没有的交互项。
  - 门禁：`cargo test -p prism_render_shading --lib` **3285 通过**（新增 3 条：零哨兵恒等与归一、倾斜 coat 法线只改 coat 高光、背光 coat 法线只归零高光——最后一条与"黑色 `coat_color`"逐通道对拍，证明衰减未被连带改动）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48 通过，含 `brdf`/`shading_resolve`/`clearcoat` 全链）；touched 文件 clippy 无告警。
  - **刻意偏差**：KHR 规定"无 clearcoat 法线图时 coat 用**网格**法线而非基础 bump 后的法线"；本引擎在无图时仍用基础着色法线，**为保持既有材质外观逐位不变**。若要改回 KHR 语义，需要一次显式的金标准重基线——这是产品决策（外观连续性 vs 规范字面），不是遗漏。
  - **已验证的接线范围**：本项在 CPU 行为测试 + 双线（CPU/WESL）编译链接两层验证；**GPU readback 逐位对拍**是独立门禁（P2-d），不属本项。

- **P1-f（coat 组消费闭环）生产 principled Lit 路径补齐 `coat_normal` / `coat_tangent`**（§4.4 / §17.2）
  - **审计发现**：上一条记录证明了独立 `clearcoat` 瓣路径能够消费 coat 法线/切线，但生产 `RESPONSE_LIT → shade_principled → principled_direct_channels_with` 的主 BSDF 仍有一段只读基础法线；因此材质采样与 resolve 已经发布的 `SurfaceSample.coat_normal` 可能在实际 Lit 响应中成为死数据。这不是文档缺口，而是生产消费者缺口。
  - **修复**：CPU `lighting.rs` 与 GPU `brdf.wesl` 逐式接入 coat 自身的 `n·h / n·v / n·l`、各向异性 GGX `D/G` 与可选 `coat_tangent`。coat normal 只改变 coat 微表面高光；base BSDF 与两程 slab attenuation 仍使用基础法线，背光 coat 只归零 coat 高光而不误伤 base。零 coat normal/tangent 继续作为继承基础帧的恒等哨兵。
  - **门禁**：新增 CPU 行为测试，验证倾斜 coat normal 改变生产 principled 高光但不改变 base contribution，且独立 coat tangent 会改变各向异性离峰高光；新增 `shader_tests` 源码门禁，检查 `brdf.wesl` 的生产 principled 消费链与 `shading_resolve.wesl` 的 clearcoat-normal 发布链，并继续通过 WESL 编译/链接门禁。
  - **边界**：本切片不修改 `prism_reflect`、GPU benchmark 或材质 ABI；GPU 硬件 readback 对拍仍按独立门禁执行，不在本地无 GPU 环境中虚报结果。

- **P1-f（首个 lobe 组）OpenPBR coat 字段：`coat_ior` + `coat_color` 端到端落地**（§4.4 / §17.2）
  - 范围：把 clearcoat 瓣从"固定 `F0 = 0.04` 的白 dielectric"升级为 OpenPBR `coat` 组的真参数化子集——`coat_ior` 驱动**精确介质 Fresnel**（含 TIR 分支），`coat_color` 逐通道给 coat 高光着色；同时把 base 衰减从 `(1 - coat·F(v·h))²` 对齐为参考 PT 的**两宏观角**形式 `(1 - coat·F(n·v))·(1 - coat·F(n·l))`。默认 `coat_ior = 1.5`（法向入射恰为 0.04）+ 白色 `coat_color`，故仅"作者改了 IOR/颜色"才改变外观。
  - 依据：仓库自带的 path-traced 参考 `pkg/prism_render_architecture/src/reference_pt/coat.rs`（`CoatLayer` 的 `coat_ior`/`coat_color`/`fresnel_dielectric(cos, 1, ior)`）——实时金标准与 WESL 孪生都照它落地，不臆造公式。
  - 代码（全链五处同步）：schema `schema/surface.toml` clearcoat 瓣 4→8 字（新增 `coat_ior` + `coat_color` vec4f）；`GpuClearCoatLobe`（+手写 `Default`：1.5/白）与 fat `GpuSurfaceParameters`（+尾部 pad 保 16 字节对齐，112→144 B）；regenerated `material_unpack.wesl` / `surface_layout.rs`；shade-time `SurfaceSample`（CPU `lighting.rs` + WESL `brdf.wesl`）与桥接（`resolve.rs` + `shading_resolve.wesl`）；BSDF 双线（CPU `clearcoat.rs` + WESL `clearcoat.wesl`，含 `fresnel_coat_dielectric` 逐位孪生）；水栅格面的 `SurfaceSample` 显式写中性默认。
  - **ABI 版本历史**：`MATERIAL_ABI_VERSION` 4→5、schema `abi_version` 4→5——这是首个 v4 读者无法解码的 schema diff（瓣字长变了）；后来 ABI v6 因材质纹理行增加四个 VT 元数据 word 再次升级。§8 的 header/分类侧 v5 工作（P1-b/P1-h）是在 v5 上完成的历史项。
  - 门禁：`cargo test -p prism_render_shading --lib` **3282 通过**（含新增 `coat_ior_default_reproduces_the_legacy_normal_incidence_f0` / `denser_coat_ior_strengthens_the_interface` / `coat_color_tints_only_the_coat_highlight`，且既有 `zero_clearcoat_matches_principled_base`、掠射压暗、峰值加亮等性质门禁全绿）、`cargo test -p prism_render_scene --lib` **1602 通过**（shader link 48 通过，含 brdf/shading_resolve/clearcoat 全链）、`cargo test -p prism_render_material` 826+6+2 全绿；touched 文件 clippy 无告警。
  - **后续已全部落地**：`coat_roughness_anisotropy`（各向异性 coat 瓣）、`coat_normal` / `geometry_coat_tangent`（coat 自己界面的法线/切线，零向量 = 继承基础帧，恒等）、`coat_darkening`（规范 `general_darkening_formula` 的 `lerp(1, Δ, C·δ)`）都已接上；`lower_standard_material` 也已删除（外部材质统一走 OpenPBR 导入器）。详见 §13.a 的 coat 组条目。

- **变长 lobe 打包（P1-f 的前置基建，§4.4/§17.5）**
  - 范围：把"每个瓣统一 4-word 量子、按 `present_count * SURFACE_LOBE_WORDS` 定步长"这一硬编码，泛化为**按每瓣自身字长推进**的变长打包——这是 §4.4 把现有 4-word 瓣扩成 OpenPBR 全字段瓣（`P1-f`）的必要前提；在全部瓣目前仍为 4 字时，生成物与运行时行为、字节完全不变（既有穷举子集对拍/字节平价门禁全绿）。
  - 代码：
    - codegen（`pkg/prism_material_schema/src/codegen.rs`）：`uniform_lobe_words` 守卫删除，改为 `max_lobe_words`；WESL 侧按瓣生成 `PRISM_LOBE_WORDS_<LOBE>`，`prism_packed_word_count` 改为逐瓣累加，`prism_unpack_surface` 游标按各瓣 footprint 前进；Rust 侧生成 `SURFACE_LOBE_WORDS_BY_SLOT[registry_slot]`（每瓣字长），`SURFACE_LOBE_WORDS` 语义改为"最宽瓣 footprint"（不再是统一步长）；`SURFACE_MAX_WORDS` 仍为精确最坏值（core + Σ 全部瓣字长）。
    - CPU（`pkg/prism_render_material/src/surface.rs`）：`packed_len_words` / `pack` / `unpack` 全部改为按 `SURFACE_LOBE_WORDS_BY_SLOT` 求和与推进；新增 `lobe_word_count(bit)` 单点查询。新增不变量测试：每个 typed lobe 结构体字节数 == 其 schema footprint × 4。
  - 门禁：`cargo test -p prism_material_schema --lib`（13 通过，含新增 `non_uniform_lobes_get_per_lobe_strides`：把 clearcoat 加宽到 6 字后断言两侧孪生各自用 6 字步长、`SURFACE_MAX_WORDS` 随之变 42）、`cargo test -p prism_render_material`（826 lib + 6 schema_parity + 2 codegen_freshness 全绿）、`cargo test -p prism_render_scene --lib shading::resolve::shader_tests`（48 通过，重生成的 `material_unpack.wesl` 编译/链接全链验证）。
  - 说明：这是"无全局硬顶"在打包层的落实——瓣字长由 schema 每瓣声明、生成物与运行时同步，`P1-f` 逐瓣补 OpenPBR 全字段时不再受 16 字节量子天花板约束。

- **P1-g（S1 + S2）自描述反射瓣 schema + codegen**（§17.5）
  - 提交：`399db87e2`（self-describing lobe schema + S1 对拍门禁）、`cd13ba525`（WESL unpack + Rust layout codegen，S2）。
  - 落地：`pkg/prism_material_schema`（schema crate）+ `prism-material-codegen` 二进制；由 schema 生成 `material_unpack.wesl` / `surface_layout.rs`；新鲜度（generated-vs-committed）+ CPU/WESL 对拍门禁。
  - 说明：这是"自描述 lobe schema + codegen 先行"路径的首个落地，解包/布局不再手写，后续加字段/加瓣走 schema 加法。
- **P0-a 多散射能量补偿 + furnace CI 门禁**（§10）
  - 范围：以 Kulla-Conty 2017 无色多散射瓣 + Turquin 2019 彩色多次反射 Fresnel（`F_avg² E_avg / (1 - F_avg(1-E_avg))`，逐通道）替换原先粗糙的 `energy = 1 - 0.28·rough²` 直接光补偿。ABI 中性（只改 BSDF + 测试）。
  - 代码：
    - CPU 金标准 `pkg/prism_render_shading/src/gi/env_brdf/multiscatter.rs` —— 新增解析直接光 API `multiscatter_direct(f0, n·v, n·l, perceptual_roughness)`、`directional_albedo_analytic`、`average_albedo_analytic`（8 节点 Gauss-Legendre，节点/权重与 WESL twin 逐位一致）。
    - 调用点 `pkg/prism_render_shading/src/lighting.rs::evaluate_principled_direct`。
    - WESL twin `pkg/prism_render_scene/src/shaders/brdf.wesl::multiscatter_direct`（与 CPU 同名、同算法、同常量）。
  - 门禁：白炉 furnace 测试（无色全反射 `单散射 E(μo) + 多散射瓣方向反照率 = 1`，各 roughness/视角 ≤2e-2）、近镜面消失、彩色金属保色/有限/非负、`E_avg` 有界且随 roughness 单调下降；WESL 侧经 `shading::resolve::shader_tests`（48 个 shader 编译/类型检查）覆盖。
  - 验证：`cargo test -p prism_render_shading --lib multiscatter`（21 通过）、`--lib lighting`（21 通过）、`cargo test -p prism_render_scene --lib shading::resolve::shader_tests`（48 通过）；touched 文件 clippy 干净、已 rustfmt。

- **P0-b 高光抗锯齿（Toksvig / Kaplanyan-Tokuyoshi / LEAN）接入 über**（§13 表 P0-b）
  - 范围：把已落地的高光抗锯齿核（Toksvig mip 法线长度、Kaplanyan/Tokuyoshi 屏幕空间法线方差、LEAN）从"独立核"接入 über 原理化直接光瓣。ABI 中性——法线方差是**着色期量**（GGX `alpha^2` 域的 `sigma^2`），由子像素/纹素足迹推导，**不进 GPU 材质 ABI**。
  - 设计：`SurfaceSample` 新增 `normal_variance: f32`（CPU 与 WESL twin 同步），直接光把基准 `alpha^2` 经 `filter_alpha_sq`/`spec_aa_filter_alpha_sq` 加上 `min(2·variance, kappa_max)` 的核方差再开方回 `alpha`。`normal_variance == 0` 为**逐位恒等**（钳位地板 `MIN_ALPHA^2` 远低于任何 `alpha >= MIN_ROUGHNESS^2`），既有 golden 全部保持不变；`kappa_max`（`DEFAULT_KAPPA_MAX = SPEC_AA_KAPPA_MAX = 0.18`）封顶，极大方差饱和到同一钳位 `alpha`。
  - 代码：
    - CPU 金标准 `pkg/prism_render_shading/src/lighting.rs`：`SurfaceSample.normal_variance` 字段 + `Default`；`evaluate_principled_direct` 用 `gi::specular_aa::normal_variance::filter_alpha_sq` 过滤 `alpha`。
    - 构造点同步：`resolve.rs::surface_sample_from_parameters`、`cloth_advanced.rs` 测试基面（其余均走 `..Default::default()`）。
    - WESL twin `pkg/prism_render_scene/src/shaders/brdf.wesl`：`SurfaceSample.normal_variance` + `principled_direct` 调 `prism_render_scene::shaders::specular_aa::spec_aa_filter_alpha_sq`（与 CPU 逐位同算术、同常量、同参序）。
    - 核本体（本阶段前已落地、本阶段接入）：CPU `gi/specular_aa/{mod,toksvig,normal_variance,lean}.rs` + WESL `shaders/specular_aa.wesl` + 对拍 `shading/specular_aa/{mod,shader_tests}.rs`。
  - **恒等旁路 + 生产足迹**：无有效 normal-map 前向足迹时 `normal_variance` 保持 `0.0`，而 `0.0` 在数学上是**精确恒等**（`filter_alpha_sq` 在 `variance = 0` 时返回原值，任何既有金标准逐位不变）。当前主 resolve 已从同一材质纹理记录、同一解析 mip 和同一 UV footprint 采样中心/前向两个 texel，并在 CPU/WESL 两线计算屏幕空间方差；真实生产消费者已经接入。仍未完成的是 GPU readback/图像级效果门禁，以及无有效前向足迹时的烘焙方差图输入。MaterialX parser/runtime adapter 与受限 procedural 图求值/首片 VT 烘焙已落地。
  - 门禁：`cargo test -p prism_render_shading --lib lighting`（22 通过，含 `specular_aa_variance_is_identity_at_zero_and_coarsens_the_peak`：恒等 + 单调粗化 + κ 饱和）、`--lib gi::specular_aa`；`cargo test -p prism_render_scene --lib shading::resolve::shader_tests`（48 通过，编译 brdf.wesl + specular_aa.wesl 全链路）、`--lib shading::specular_aa`；touched 文件 clippy 干净、已 rustfmt。

- **P2-h 原理化分层：coat/base 两程能量耦合**（§17.2 / §13 表 P2-h）
  - 范围：把运行时 über 原理化回退瓣（`evaluate_principled_direct`）里 coat 对 base 的衰减，从原先**单程**微表面半向量 `(1 - coat·Fc(v·h))` 升级为**物理两程宏观角透射** `(1 - coat·Fc(n·v))·(1 - coat·Fc(n·l))`——radiance 进（视线）出（光线）各穿一次电介质 coat，各被 coat Fresnel 过滤一次。coat SPECULAR 高光仍取 `v·h`（微表面反射正确角）。ABI 中性（只改 BSDF + 测试）。依据 Weidlich–Wilkie 2007 §4 / Burley 2015 clearcoat 层叠。
  - 恒等性：`Fc` 复用与主瓣同一份 `fresnel_schlick`，`clearcoat == 0 ⇒ (1-0)·(1-0) = 1` 为**逐位恒等**，既有 golden 全部保持；原单程在掠射（`v≈l ⇒ v·h≈1 ⇒ Fc≈0.04`）几乎不压暗 base，两程在掠射按宏观角 `Fc` 显著变暗，修正了漏光。
  - 代码：
    - CPU 金标准 `pkg/prism_render_shading/src/lighting.rs::evaluate_principled_direct`（两程衰减）。
    - WESL twin `pkg/prism_render_scene/src/shaders/brdf.wesl::principled_direct`（与 CPU 逐位同算术、同常量、同参序）。
    - 顺带修复：专用 clearcoat 瓣 `pkg/prism_render_shading/src/clearcoat.rs::evaluate_clearcoat_direct` 的 base 多散射补偿此前仍是 P0-a 之前的粗糙 `1 - 0.28·rough²` 标量，与升级后的主瓣脱钩；现统一改走 `multiscatter::multiscatter_direct`，恢复「无 coat 时 base == 原理化瓣」不变量（`zero_clearcoat_matches_principled_base` 对拍）。
  - 门禁：`cargo test -p prism_render_shading --lib`（3192 通过，含新增 `clearcoat_two_pass_coupling_identity_and_grazing_darkening`：coat=0 恒等 + 掠射压暗强于正入射，及回绿的 `zero_clearcoat_matches_principled_base`）、`cargo test -p prism_render_scene --lib shading::resolve::shader_tests`（48 通过，编译 brdf.wesl 两程路径）；touched 文件 clippy 干净、已 rustfmt。
  - **后续已落地**：`coat_darkening` 按规范 `general_darkening_formula` 接上（`E_F` 闭式拟合 + `K = lerp(K_s, K_r, r_b)` + `Δ` + `lerp(1, Δ, C·δ)`），CPU 与 WESL 双线同改。本项当年只落地的「两程透射」半边，现已被闭式 slab 透射取代（`t_slab = (1−f_v)(1−f_l)/(1−f_v·f_l)`）。
  - **P2-h reference parity 增量（历史快照）**：adapter 将 production `SurfaceSample.base_weight` 作为独立参数写入 `reference_pt::Bsdf::ClearcoatDiffuse`，不再烘进 albedo；reference `ClearcoatDiffuse::new_weighted` 对完整 Oren–Nayar base 响应（含多散射补偿）加权，coat lobe 保持独立。输入校验后支持 diffuse roughness、base weight 和 coat-medium tint；当时 `reference_pt::clearcoat_diffuse` **8 passed**、`reference_pt_adapter` **9 passed**，小图 `compare_pixels` parity 为 `max_abs < 3e-5`。当时关于 metallic/其他响应瓣“未覆盖”的结论已由后续 `OpenPbrMaterial` 与 adapter 多瓣映射取代；coat-frame 扩展仍显式拒绝，且这些 CPU 证据从未宣称 GPU 全材质 readback 或 path-traced 场景图像 parity。

- **P1-e 贵瓣采样数按画质档缩放（SSS / 透射 / 多次散射，ABI 中性 pass uniform）**（§7.2 / §13 表 P1-e）
  - 范围：把 SSS 预积分 / 可分离卷积、屏幕空间透射扩散归一、天空多次散射 LUT 的**采样数**统一由画质档驱动，模型/布局/置换 key 全部不变，采样数以**普通 pass uniform** 上传（非 PSO 置换键），档间切换平滑、无弹跳/瓣塌缩。High 档 = 历史内置采样数，**无视觉回归**。
  - 代码：
    - 画质模型 `pkg/prism_render_shading/src/quality.rs`：`ShadingQuality {Low,Medium,High,Ultra}`（`Default = High`）→ `LobeSampleBudget`（5 个 u32 采样数：SSS 预积分 / 可分离卷积 / 透射剖面 / 多散射方向 / 多散射行进），含钳位（最小值 / 强制奇数不小于三）与总采样数聚合。
    - 贵瓣 `*_for_budget` 适配器：`gi::subsurface::{preintegrated,separable}`、`gi::translucency::diffusion::profile_radial_energy[_for_budget]`（径向能量以中点积分，`r_max = 48 d` 使 `e^{-r/(3d)}` 尾部截断 < 1e-7）、`gi::sky_lut::multiscatter_lut::bake_multiscatter_lut_for_budget`；crate 根再导出统一入口。
    - WESL 孪生 `pkg/prism_render_scene/src/shaders/lobe_budget.wesl`：`struct LobeSampleBudget`（字段序与 Rust 逐一对应）+ `LB_MIN_*` 常量 + `lb_clamp_min` / `lb_force_odd_at_least_three` / `lb_clamped` / `lb_total_samples`，与 thin_film.wesl 头部范式一致。
    - 对拍门禁 `pkg/prism_render_scene/src/shading/lobe_budget/{mod,shader_tests}.rs`：一个真实 `@compute` link-test 引用 WESL 全部导出（含结构体），覆盖编译 / 可见性 / 签名。
  - 门禁：CPU 侧 budget/贵瓣门禁已有历史通过记录；当前工作树新增的 GPU budget upload、resolve 选择器消费与 readback 门禁仍待 manifest/API seam 收口后重跑，不能沿用旧快照宣称本轮通过。
  - **设计上就是 ABI 中性**：采样数走 pass 级 uniform（按目标平台/画质档给出），**不进** GPU 材质 ABI、不进 permutation key——这是刻意的：采样预算是 pass/平台策略，不是材质属性。High 档取值恒等于历史采样数（逐位不变）。当前已接入 GPU uniform 上传，并由 resolve 的贵瓣选择器消费预算上限；五个具体 sample-count 字段尚未进入 SSS/透射/多散射生产 GPU kernel，GPU readback/质量档验收仍待完成。

**🟡 部分完成**

- **P3-e 随机单瓣采样（blue-noise 低差异序列 + TAA，§17.4，shading 域内落地）**（§17.4 / §13 表 P3-e）
  - 范围：贵瓣组在全额采样代价过高时**不塌缩瓣集**，改为按预算**随机选一个瓣**求值、以 `1/p` 权重保持无偏，并配逐帧去相关的确定性低差异序列供 TAA 累积收敛。本阶段落地其**着色数学核 + GPU 孪生**：
    - 权重归一：`lobe_write_probabilities` / `lobe_weight_probability` / `lobe_estimator_weight`（`1/pdf`）、`lobe_sanitize_weight`、全零权重的退化处理；
    - 确定性去相关序列：R2 低差异二维序列（`lobe_r2_sample_2d`，`LOBE_SAMPLING_R2_A1/A2` = 塑料常数倒数）+ 逐像素 seed（`lobe_pixel_seed`）+ 奇 temporal stride（`lobe_temporal_stride`）+ 旋转的左移 16（`lobe_rotate_left_16`，与 WESL `(x<<16)|(x>>16)` 同结果）；
    - 选择/估计：`lobe_select` / `lobe_select_blue_noise`（简单 CDF 游走）/ `lobe_estimate` / `lobe_full_sum`（全额参考），以及 `LobeSamplingPolicy`/`LobeSample`/`LobeSamplingMode` 与 P1-e `LobeSampleBudget` 的耦合——Low/Medium 走单瓣、High/Ultra 回退全额，`with_global_scale` 下压后 High 亦自动转单瓣。
    - WESL 孪生 `pkg/prism_render_scene/src/shaders/lobe_sampling.wesl`（逐位同算术/常量/参序）+ `@compute` link-test `pkg/prism_render_scene/src/shading/lobe_sampling/{mod,shader_tests}.rs`。
  - 代码：`pkg/prism_render_shading/src/lobe_sampling.rs`（CPU 金标准，1015 行）、`pkg/prism_render_scene/src/shaders/lobe_sampling.wesl`（276 行）。提交 `324d1c767`（数学核+孪生）。
  - 门禁：`cargo test -p prism_render_shading --lib lobe_sampling`（**22 通过**：无偏性收敛、确定性、去相关、全零/单瓣/退化有限性、概率归一等）、`cargo test -p prism_render_scene --lib shading::lobe_sampling`（link 1 通过）、全量 `-p prism_render_shading --lib` **3279 通过**零回归；touched 文件 clippy 干净。
  - **接线状态（明确到可执行项）**：GPU pass uniform 上传与 `glint/measured` 贵瓣选择器的预算上限消费已接入 resolve；仍未完成的是 SSS、透射 profile、多散射等五个具体采样数字进入生产 GPU kernel，以及 GPU readback 的质量档验收。CPU fixture 与 WESL link-test 不能替代这些生产验收。

- **P2-f 超集合规门禁 + 向下投影导出器（§4.5 约束 1/2/3，结构/契约半边）**（§4.5 / §17.5.3 ⑥）
  - 范围：把 §4.5 的三条硬约束从"人工审读约定"落成**可机检的代码契约**。本阶段落地其中不依赖外部 OpenPBR 参考实现的**结构半边**：
    - **位区隔离（约束 2）**：`LobeMask` 新增 `KHR_REGION`（OpenPBR 规范核心区）与 `EXTENSION_REGION`（扩展区），及其 `canonical_region` / `extension_region` / `is_pure_openpbr` / `region_of` / `LobeRegion`；两区位段互斥且恰好铺满已定义瓣。位区的**数据来源是 schema**（`pkg/prism_material_schema/schema/surface.toml` 的 `namespace` 列），codegen 生成的 `LobeLayout` 新增 `uid` + `namespace` 字段；`surface.rs::region_masks_match_the_schema_namespaces` 与 `tests/schema_parity.rs::schema_namespaces_match_lobe_mask_regions` 对拍 schema↔生成表↔手写区，任一处漂移即 CI 标红。
    - **向下投影（约束 3）**：`project_to_openpbr(&SurfaceParameterBlock) -> OpenPbrProjection`——保留核心 + 全部 `KHR` 区瓣、丢弃扩展瓣，并**逐瓣显式记录** `DroppedLobe{ id, uid, namespace, bit, approximated_by }`。`approximated_by` 走一张 `CORE_CARRIERS` 表，当前为空：NPR_FACE（PRISM 风格化 SDF 面阴影）在 OpenPBR 无对等瓣，故**诚实标注为 outright drop（`None`）而非臆造近似**；另设 `unknown_bits` 承接损坏/未定义位，保证投影**全函数不 panic**。投影单向（超集→基集）、幂等（对投影结果再投影即无损恒等）。
    - **合规门禁（约束 1 的身份半边）**：`openpbr_conformance(&SurfaceParameterBlock) -> OpenPbrConformance{Conformant|NotApplicable|Breached}`——对纯 `KHR` 面，断言投影是**逐字节恒等**（`projection.block.pack() == block.pack()`），即"关掉扩展，Prism 就是 OpenPBR"；非纯面返回 `NotApplicable`（先投影再判）；纯面被改动则 `Breached`（内部不变量破坏，CI 失败）。
  - 代码：`pkg/prism_render_material/src/openpbr.rs`（新模块，投影 + 门禁 + 7 用例）、`surface.rs`（位区常量/方法 + 2 用例）、`tests/schema_parity.rs`（schema↔区 端到端门禁）、`pkg/prism_material_schema/{src/lib.rs,src/codegen.rs,schema/surface.toml}`（`Namespace::as_str`/`is_openpbr_core` + 生成 `uid`/`namespace`）、生成物 `surface_layout.rs` 重生成。
  - 门禁：`cargo test -p prism_render_material`（**826 lib + 6 schema_parity + 2 codegen_freshness 全绿**）、`cargo test -p prism_material_schema`（12 通过）、`cargo check -p prism_render_material_gpu -p prism_render_shading` 干净；touched 文件 clippy 无告警。
  - **响应级半边已落地（第六~九片）**：约束 1 拆成两层——① **参数块层**（`openpbr_conformance` 的投影不动点）本项已落；② **响应层**新增 `prism_render_shading::openpbr_reference`——一份**从规范逐式转写、与实时着色器零共享代码**的独立 oracle（介电 Fresnel、金属 F82-tint、coat 各公式、EON 漫反射），加上**白炉门禁**（7 个规范配置全部到 1.00 ± 2%）。定位仍按用户口径：对齐**语义/标识符/能量不变量**，不照抄参考实现的计算路径（例如各向异性宽度映射仍用引擎统一的 Burley/Disney `aspect`，规范曲线只作对照）。

- **P2-d thin_film 虹彩瓣：Airy 反射率 GPU twin + 原理化高光 Fresnel 接线（shade-time，ABI 中性）**（§10 / §13 表 P2-d）
  - 范围：薄膜干涉（Belcour–Barla 2017 单膜 Airy 反射率）已有完整带测试的 CPU 金标准 `pkg/prism_render_shading/src/gi/material/thin_film.rs`。本阶段在其基础上：①补齐 metal 逐通道基底 IOR 变体；②落地 WESL 孪生；③把虹彩**真实混入原理化高光 Fresnel**（CPU + brdf.wesl 逐位孪生），以 **shade-time `SurfaceSample` 字段**驱动（照搬 P0-b `normal_variance` 恒等旁路范式），权重 0 时逐位恒等。此接线**不碰** über GPU 材质 ABI 打包（`LobeMask::THIN_FILM` 新位 + 3-word 块），属 shading 域内、与基础设施线不冲突。
  - 代码：
    - 逐通道基底 IOR：`thin_film.rs` 新增 `base_ior_from_f0`（反解 `f0=((n-1)/(n+1))²` ⇒ `n=(1+√f0)/(1-√f0)`，glTF `KHR_materials_iridescence` 口径）与 `iridescent_fresnel_rgb`（按 RGB 三原色逐通道从 `f0` 还原基底 IOR 再评 Airy，使有色金属 `f0` 正确着色薄膜干涉）；厚度 0 时逐通道回落到各自基底的裸介质 Fresnel。配套 WESL twin `tf_base_ior_from_f0` / `tf_iridescent_fresnel_rgb`。
    - WESL twin `pkg/prism_render_scene/src/shaders/thin_film.wesl`：与 CPU 逐位同算术/钳位/地板的 `tf_transmitted_cos`（Rust `Option<cos_t>` 的 TIR 以负哨兵 `< 0` 编码，仅控制流不同、算术顺序不变）、`tf_fresnel_amplitudes`、`tf_fresnel_dielectric_unpolarized`、`tf_optical_phase`、`tf_airy_one`、`tf_airy_reflectance`、`tf_iridescent_reflectance_rgb`、`tf_base_ior_from_f0`、`tf_iridescent_fresnel_rgb`，以及配套各向异性 GGX 辅助（`tf_anisotropic_alphas` / `tf_ggx_aniso_ndf` / `tf_smith_g1_aniso` / `tf_normalize_or`）与常量（`TF_MIN_COS/MIN_IOR/MIN_ALPHA/MIN_POSITIVE/PI`、三原色波长 630/532/465 nm）。
    - shade-time 字段：`SurfaceSample`（`lighting.rs` 结构体 + `Default` + brdf.wesl 孪生结构体）新增 `iridescence`（权重，默认 0）/ `iridescence_thickness_nm`（默认 0）/ `iridescence_ior`（默认 1.3，glTF 口径）三字段。默认权重 0 ⇒ 高光 `mix3`/`mix` 原样返回 Schlick 项，老金标准逐位不变；WESL `SurfaceSample` 以 `var` + 字段赋值构造、WGSL 零初始化，新字段天然为 0（恒等）。CPU 侧非 `..Default` 全字段字面量站点（`resolve.rs::surface_sample_from_parameters`、`cloth_advanced.rs::base_surface`）同步补三字段。
    - 高光混入：`lighting.rs::evaluate_principled_direct` 与 `brdf.wesl::principled_direct` 在同一 `v_dot_h` 余弦下把 Schlick Fresnel 向 `iridescent_fresnel_rgb` 按 `iridescence` 权重 `mix`；`iridescence==0` 走原路径（恒等），`>0` 才评薄膜。两侧逐位同序。
    - 对拍门禁 `pkg/prism_render_scene/src/shading/thin_film/{mod,shader_tests}.rs`：仿 `shading/specular_aa/` 以一个真实 `@compute` link-test 入口引用全部导出符号（含新 `tf_base_ior_from_f0`/`tf_iridescent_fresnel_rgb`），覆盖 import 可见性/签名/类型检查。`brdf.wesl` 现 import `thin_film.wesl`，`shading::resolve::shader_tests` 的 deps 数组已登记 `thin_film.wesl` 并把定长 `[...; 16]` 升为 `[...; 17]`。
  - 门禁：`cargo test -p prism_render_shading --lib thin_film`（CPU 金标准 24 通过，含逐通道 IOR 往返 / 厚度 0 回落 / 有色膜着色 5 项新金标准）、`-p prism_render_shading --lib` 全量 **3197 通过**（权重 0 恒等，老金标准零回归）、`-p prism_render_scene --lib shading::thin_film`（link 1 通过）、`--lib shading::resolve::shader_tests`（brdf→thin_film 全链 48 通过）；已 rustfmt。
  - **ABI 接入已落地**：`thin_film` 现在是**一等 ABI 瓣**（`LobeMask::THIN_FILM`，KHR slot 6，`thin_film_weight` / `_thickness`（µm）/ `_ior`），`prism_unpack_surface` 低位优先聚集自动容纳；NPR_FACE 为给规范段让位从 bit 6 迁到 bit 16，位区隔离成为校验期事实（§4.5 约束 2）。P2-a 的受限 MaterialX 到 runtime adapter 与 P2-b 的 bounded procedural bake 首片均已有代码；完整作者图求值、编辑器集成和方差图产线仍待完成。


- **开放瓣 CPU 金标准 + WESL 孪生：程序化 glint / 实测·表格化 BRDF（§17.6，shading 域内落地）**（§13 表 开放瓣）
  - 范围：两类开放词汇表瓣的**着色数学**先行落地为独立带测试模块——① 程序化 glint（闪烁微表面）BRDF：GGX NDF + hash/uniform + 轴量化 + Poisson（Knuth/Gaussian 两档）+ 无偏估计 `E[D_glint]=D` + 能量守恒 + strength=0 恒等旁路；② 实测/表格化 BRDF：Rusinkiewicz 坐标变换 + sqrt 轴 warp + 三线性插值 + BRDF 加权重要性采样 + pdf + 合成表（GGX+Lambert）+ 能量/互易/非负诊断。两者均配 WESL 孪生并以 `@compute` link-test 验证全导出符号编译/链接。
  - 代码：`pkg/prism_render_shading/src/{glint,measured_brdf}.rs`（CPU 金标准）+ `pkg/prism_render_scene/src/shaders/{glint,measured_brdf}.wesl`（孪生）+ `pkg/prism_render_scene/src/shading/{glint,measured_brdf}/{mod,shader_tests}.rs`（对拍）。提交 `d95bd3844`（measured BRDF）、`32017808f`（glint）。
  - 门禁：`cargo test -p prism_render_shading --lib glint`（glint CPU 全绿）、`--lib measured_brdf`（18 通过）、`cargo test -p prism_render_scene --lib shading::glint` / `shading::measured_brdf`（link 各 1 通过）；全量 `-p prism_render_shading --lib` 3257 通过。
  - **ABI 接入已具备路径**：`thin_film` 已按"新 lobe = 新 `LobeMask` 位（KHR 低位段）+ 变长字段块 + `prism_unpack_surface` 低位优先聚集"走通（且是规范段新增位、私有瓣走 `EXTENSION_SLOT_BASE = 16` 起的扩展段，由 schema 验证器强制）；开放的 glint / 测量 BRDF 瓣按同一路径接入即可（P2-c）。

**◐ 部分完成（按 §13.a 当前表为准）**：P2-e 的逐区域 illumination 运行时已完成，剩余仅为作者侧 `respond_custom` WESL；P1-a 的解析 LOD、Material-VT source/residency/publication、兼容 source 的 non-bindless source-backed fallback 与 resolve 采样链已有实现，剩余是默认主 render pass 跨设备图像门禁与生产验收闭环，不能再概括成“纹理段全面切到 VT 页引用”。P3-a 已有 shade-page writer、自动 demand→job 构建和 `shading_resolve` group 8 consumer；剩余是端到端主 render pass publication/readback/parity 与时序/失效闭环，不是“producer、resolve bind group/shader sampling 均缺失”。P3-b 的入射辐照度缓存语义已在独立 GPU slice 落地，完整多光源/GI/SSS/emission 生产接入及主帧门禁仍未完成。其余 P2-a/b/i 作者链、P3-c~e pass/TAA 接线按 §13.a 明确边界推进。

**破坏性说明**：P1-b 一次性弃 v4，不做兼容垫片；旧 `MaterialRecord`/`GpuMaterialHeader`/`lower_standard_material`/所有 `MAX_*` 常量直接改写或删除。

> **汇总口径更正**：本节及 §13.a 当前状态表覆盖本文较早的历史快照；旧快照中“未开始”的 P1-d（引擎侧）、P2-a 首片、P1-a VT 消费链、P2-e 区域 illumination 和 P3-a shade-cache consumer 已有后续实现记录。判断完成度时应区分独立切片/局部消费与完整主帧端到端闭环。
>
> **P2-a 状态修订（2026-10-16）**：`pkg/prism_render_material_authoring` 已不再是空 crate。当前已实现受限 MaterialX IR、OpenPBR/Standard Surface 到 `prism_render_material::GpuSurfaceParameters` 的 loss-aware adapter，以及显式导出的 `evaluate_connection` 纯数值求值器（add/subtract/multiply/divide/mix/clamp/convert、图引用、graph interface、graph output、跨 graph 递归、环检测、断开/歧义、维度与有限值校验）；不支持的程序化/纹理节点返回 `UnsafeConnection`，不会静默回退。adapter 已真实消费该受限纯表达式子集；新增 `MaterialArchetype` 的 Metal/Skin/Cloth/Glass/Foliage/Toon/CarPaint/Water 八类稳定模板。当前作者层定向测试为 **26 项**（MaterialX 19、evaluator 5、archetype 2）并通过。完整节点图 bake/VT、nested graph instance 外部参数注入、`author_node`/`nodedef` 完整往返和编辑器集成仍未完成，不能将本首片记为完整 P2-a。


> **P2-b 状态补记（2026-10-16）**：新增受限 procedural MaterialX 路径：parser 明确允许 `texcoord`/`texcoord2`、`noise`、`curve`/`ramp`、`add`/`plus`、`multiply`/`mult`、`mix`/`blend`，并允许曲线节点的 `points` 属性；`lower_procedural_graph` 将单输出图降低为 runtime `MaterialGraph`，`bake_procedural_graph` 复用生产 `bake_procedural_vt` 输出 `MaterialVtSourceSnapshot`。当前门禁覆盖 deterministic RGBA8 mip-chain / VT source bake，以及 unsupported node 的 fail-closed。仍未完成：完整 MaterialX 节点集、nested graph instance 外部参数注入、方差图烘焙、编辑器 authoring、`author_node`/`nodedef` 往返。

> 本补记和上方 P2-b 状态表覆盖本节更早将 P2-b 标为未开始的历史措辞；后续审计以本补记中的 bounded procedural slice 和明确剩余项为准。

#### 13.a.1 code-truth 审计（剩余路线图项 · 逐项证据）

下表是"**以代码为准**"的剩余工作清点。历史实现记录中的
`prism_render_scene --lib` **1602** 是 **2026-10-13 的记录时快照**，不是当前工作树的
测试总数；本轮尝试以 `cargo test -p prism_render_scene --lib -- --list` 重新枚举时，当前
工作树在测试列表构建阶段即因 `texel_cache::gpu::dispatch` 重复模块声明及重复导出而失败，
因此本节不伪造一个新的总数。其余门禁记录为当时记录的快照：CPU 侧
`prism_render_shading --lib` 3377、`prism_render_app --lib` 114、
`prism_render_material` 851+2+1+7+6、`prism_material_pcm` 28、
`prism_material_schema` 19；真机侧越沙盒 `PRISM_REQUIRE_GPU=1`：硬件解码 66 +
纹理 LOD / glint / 动态通道 / 测量 BRDF / 单瓣采样器各 1。

| 项 | 状态 | 证据 | 余下 |
| --- | --- | --- | --- |
| **P1-a Material-VT** | **生产采样/发布链已接入；系统级验收部分完成** | source capture、按实际材质引用裁剪、residency/atlas upload、completion-gated publication、material-row 同帧重发、单层 source 的格式/geometry 归一化 portable fallback、Material-VT bind group 与 `shading_resolve` sampling 已有实现；解析 UV LOD 与定向 GPU slice 见 §7.1/§13.a | 默认主 render pass 全帧图像 parity、跨设备验收，以及 direct per-material authored binding 路径 |
| **P1-b** | 完成 | `material_header_abi.rs` 逐字段镜像门禁；§13.a 记录 | — |
| **P1-c** | 完成 | `bake.rs`（层栈 → 纹理空间混合）、硬顶删除记录 | — |
| **P1-d 置换治理** | **完成（引擎侧）** | `pipeline_cache.rs`：内容键 + 引用计数 ✔、后台 `PipelineCompiler` worker、ready/pending/waiting/canceled 状态机、全瓣 über fallback、`MAX_IN_FLIGHT_COMPILES` 背压、每帧 `pump_pipeline_compiles` 接线、`prewarm` 批量预热 API；`bin_class` 扩到 19-bit lobe set ✔。真机 cold-compile 测试已落地 | archetype 模板内容/热门 key 集合由 P2-a 编辑器提供（引擎 API 已就位） |
| **P2-a** | **部分完成（受限作者前端 + runtime adapter + artifact seam）** | `prism_render_material_authoring`：MaterialX 子集 IR、受限纯数值节点图求值、graph interface/output 与跨 graph 递归、OpenPBR/Standard Surface → `GpuSurfaceParameters` 映射、支持/不支持字段报告、八类稳定 archetype 模板；受限 `nodedef` → PCM `author_node` 映射已覆盖 7 个 canonical operator 及 `plus`/`mult`/`blend` 别名，并由 evaluator/artifact identity/value 测试守门；nested graph 外部参数已按 concrete binding/default 校验；image binding 可进入既有 Material-VT row/MaterialRecord artifact | 完整 MaterialX 节点图求值、编辑器集成、完整节点词汇和全量 response/reference parity |
| **P2-b** | **部分完成（受限 procedural + VT authoring slice）** | `prism_render_material_authoring` 已提供 MaterialX procedural graph → runtime `MaterialGraph` → `MaterialVtSourceSnapshot` 的 bounded lowering/bake，并由 `MaterialArtifact` 接入；image → `MaterialVtSourceSnapshot` → `GpuMaterialTexture` row 复用现有生产契约；parser 对已支持类别显式 allowlist，其他节点和非法 source 结构化拒绝；受限 author-node alias 语义不另造 runtime identity | 完整 MaterialX 节点集、方差图烘焙、编辑器 authoring、完整 author_node/nodedef 词汇往返与 response/reference parity |
| **P2-c** | 完成（两个开放瓣） | glint + measured 的 ABI/双线/真机对拍（§17.6、§13.a） | MaterialX `author_node`/`nodedef` 完整往返（编辑器前端仍未完成） |
| **P2-e 四线正交运行期** | **部分** | `Illumination` 四值 ✔、分类到 `Npr`/`Unlit`/`Custom` ✔、per-tile 9-way 分类 ✔；**逐区域 illumination 运行时首片已落地**：visibility raster 只接受 texture/sampler 的已发布 generation，stale/未发布/越界回 sentinel，并由分类 pass 在 header 声明 feature 时选择 Lit/Stylized；CPU 分类镜像同步（见本轮门禁）| 作者侧 `respond_custom` WESL 尚未实现 |
| **P2-g** | 完成 | header 4 word 动态段 + 四轴解析调制 + dissolve 覆盖度进 alpha/OIT + 真机对拍（§17.1、§13.a） | — |
| **P2-i 全 kind manifest + codegen** | **非编辑器完成（受限 author_node 实例已落地）** | `prism_material_schema` 现已覆盖 lobe（含 closure 分类链接）、channel、response_mode、cache_aux 与 identity-only 的 provider/transfer/downgrade/composite：codegen 产出 `SURFACE_LOBE_CLOSURES`、`SURFACE_CHANNELS`、`SURFACE_RESPONSE_MODES`、`SURFACE_CACHE_AUX`、`SURFACE_IDENTITY_EXTENSIONS`；header 常驻非-lobe 槽位致密、identity-only 行零槽，全部与 PCM 目录双向对拍（见 §13.a）。第 9 类 `author_node` 已有 7 个受限纯数值 PCM 实例，MaterialX `plus`/`mult`/`blend` 只映射到 canonical identity；本轮 evaluator 测试验证 nodedef、manifest 与数值结果一致 | **编辑器/全量作者部分**：完整 MaterialX 节点词汇、graph/MaterialArtifact 接入、编辑器 authoring |
| **P2-j** | 完成 | 类表由 PCM 注册表 + lobe 目录派生、穷举平价门禁、WESL `CLASS_*` 平价门禁、类数由表驱动（§5.2、§13.a） | — |
| **P3-a~d 解耦着色** | **P3-a 局部生产切片已接线；完整 shade-cache 闭环未完成** | `shading/texel_cache/` 有稳定 key、预算、generation/epoch 生命周期、active/staging 与 completion proof；GPU writer、自动可见性 demand→page allocation/chart provenance/writer-job 构建、独立 shade page-table，以及 `shading_resolve` group 8 consumer 已落地。Material-VT source→residency→queue upload→completion publication 与主材质 group 5–8、VT sampling 也已接线。两类 cache 使用不同 ABI/资源；已有独立 GPU slice/readback 不等同于完整默认主帧闭环。 | shade jobs 到 active page publication 的生产生命周期、默认主 render pass 端到端 hardware readback/parity、feedback 驱动粗 mip/失效/时序复用；其后再扩展 P3-b~d 的 GI/SSS/emission 等消费和质量门禁 |

> **历史快照（2026-11-10，当前覆盖见 §18 与核验文档 §0.0.3/§7.23/§7.25.2）**：当时 P0-material 的 Native composite 已声明/消费 group 2，读取并解包材质与 execution tables，有限消费 base-weight/metalness/transmission/emission 参数；但仍不是 canonical response，registered kind 2 走受限路径，execution plan 的 blend/mask/domain 语义未消费。生产入口使用带材质 bindings 的 target-aware pass，frame graph 声明 buffer reads；allocation byte-generation COW 首片已实现；共同逻辑 registry generation、完整 SurfaceData、canonical resolver 与默认全帧 parity 未完成。P1-a 的 source 捕获、resident upload、completion-gated publication、单层 source 格式/geometry 归一化 portable fallback 与 `shading_resolve` Material-VT 采样已有生产实现；仍缺主帧同代可见性、默认主 render pass 全链图像验收、跨设备图像验收及 direct per-material authored binding。P3-a 的自动 demand→page/job 构建及 group 8 consumer 已接线；仍缺主 render pass 全链 publication/readback/parity，以及 feedback 驱动的粗 mip、失效与时序复用。P3-b 尚未覆盖完整多光源/GI/SSS/emission 生产消费。P2-e 作者侧 custom response WESL、完整作者图词汇、编辑器集成与 response/reference parity 仍未闭合；本轮已实现受限 nested graph 外参校验、canonical `author_node` identity、image/procedural VT authoring 到既有 `MaterialArtifact`/MaterialVt/MaterialRecord 契约的接入，并由 authoring 全 targets 49 项门禁守护。该 slice 不等于完整 MaterialX 或默认主帧完成。

> **历史快照（2026-11-10；当前覆盖见 §18 与核验文档 §0.0.3/§7.23/§7.25.2）**：Material-VT 已补上 UV0 affine context → stable material row → group 1 binding 13 → resolve/VT demand 的同一变换与 generation fail-closed；当时 UV1 因几何 ABI 缺少顶点流而拒绝、GI evaluator 处于 trace→evaluator→candidate 的生产调度接线阶段。当前 UV1 已有 location 4 输入/UV0 alias，evaluator 已有 texture rows/VT/bindless 两条资源路径；完整主帧 GPU/CPU parity 与材质响应覆盖仍未完成。
> snapshot 缺失时不再静默降级，详见核验文档 §7.14。其余路线图项要么已完成（上表），要么按 goal 明确挂在编辑器前端（MaterialX / 节点图 / 作者 WESL）。

### 13.5 P3 远期：解耦着色 / texel-space shading（性能上限最高，工程最重）

不在屏幕空间逐像素着色，而在**对象/纹理空间**着色，结果写入着色缓存页、跨像素/跨帧复用；按 mip 摊销 → **天然 LOD + 消除 overshading**。性能天花板最高但工程最重，列为 **P3 远期选项**，严格作为**独立性能子系统**推进，不与 über 重构（P0–P2）耦合——über 先落地，解耦着色作为可选 pass 叠加。**完整深化设计（架构 / 四线分离求值 / 着色率 / 失效 / seam / 一致性 / 易用 / 门禁 / 风险解法）见 §14。**

---

## 14. 解耦着色（texel-space / object-space shading）深化设计

> 定位：**P3 性能上限层**。把"着色"从屏幕空间逐像素解绑，改为在**对象/纹理空间**按需着色、写入**着色缓存**，跨像素跨帧复用，按 mip 摊销。目标是在不改 OpenPBR über 模型（§4/§8）、不改四线正交语义（§3.5）的前提下，拿到"消除 overshading + 天然 LOD + 可摊销光照"的性能天花板。全程**复用现有 `texture_streaming` 地基**，不另造 VT；不保留任何旧着色路径对外 API（屏幕空间着色退化为"缓存未命中回退路径"，不是并行栈）。

### 14.1 对标与借鉴（取其形，去其短）

| 项目 / 技术 | 借鉴点 | Prism 取舍 |
|---|---|---|
| **育碧 Deferred/Texel Shading**（Far Cry 系） | 着色与光栅解耦，纹理空间着色由 VT 承载，feedback 驱动"要着哪些 texel" | **核心借鉴**：复用 VT feedback→priority→budget 链(`feedback.rs`/`scheduler.rs`)驱动"着色需求"，不是只驱动"采样需求" |
| **UE5 Lumen Surface Cache** | 对象空间低频光照缓存 + 预算重着色 + 时序复用 | 借其"按预算分帧重着 + 时序累积"的失效摊销；但我们缓存**材质响应**而非仅间接光，分辨率随 mip 自适应 |
| **Decoupled Deferred Shading（Liktor/Dachsbacher 2012）** | 着色样本 memoization 缓存，着色率与可见性率解耦 | 借其"着色样本去重/复用"思想，落到 VT 页粒度（而非 micropolygon） |
| **RenderMan Reyes / Pixar Ptex** | 纹理空间着色 + **per-face 无缝参数化**（Ptex 无显式 UV seam） | 借 Ptex 式**按几何面片分配缓存 tile**，从根上回避 UV seam（§14.6） |
| **id Tech MegaTexture / 现 `texture_streaming`** | 虚拟纹理页表 + residency + 预算调度 | **直接复用**：着色缓存 = "可写 VT 页"，页表/残留/调度/图集全部沿用 |
| **COD/VRS、Nanite 材质** | 屏幕空间可见性率与着色率解耦（VRS）、per-tile 分类 | 作为**回退路径**与补充：缓存未命中/视角相关项走屏幕空间 + per-tile 分类(§8.3) |

一句话：**用 VT 的"按需、分级、预算"机制去调度"着色"而不只是"采样"**；对象空间缓存复用 Lumen 的分帧重着 + 时序摊销；用 Ptex 式 per-face tile 回避 seam。

### 14.2 架构：着色缓存 = 可写 VT 页（复用地基，加法）

数据流（在现 `texture_streaming` 上加一个"着色"生产者，消费端不变）：

```
几何/可见性(vis-buffer) ──► texel feedback: 哪些对象空间页本帧可见 + 期望 mip
        │                         (复用 feedback.rs 的 PageDemand / mip_error / importance)
        ▼
着色需求表(ShadeResidencyTable)  ──► 预算调度(复用 scheduler.rs 贪心按字节/按 texel 预算)
        │  标记 Requested/Resident/Stale            │ 产出 ShadePlan{要着色的页, 要驱逐的页}
        ▼                                           ▼
对象空间着色 pass(compute) ──写入──► 着色缓存图集(复用 atlas.rs 的 tile 布局/slot_placement)
        │  对每个 texel: 解包 OpenPBR über(§8) → 按四线响应(§3.5)算"可缓存项"
        ▼
主 pass 采样着色缓存(复用 indirection.rs 二分页表) + 屏幕空间补"视角相关项" → 合成
```

复用点（全部已存在，详见 §9）：
- **页表** `indirection.rs::GpuPageTable`：二分可查；其 `w1` 低 8 位现为保留位 → 存**着色缓存 generation / valid 标志**（§14.7），零额外带宽。
- **残留状态机** `residency.rs::PageResidency`（`NotResident→Requested→Resident`）→ 扩一个 **`Stale`** 语义（已驻留但光照过期需重着），走同一优先级容器。
- **预算调度** `scheduler.rs::StreamingPlan` 贪心按字节预算 → 复用为**着色预算**（§14.4）。
- **图集** `atlas.rs::AtlasGeometry/slot_placement`：着色结果写进 tile；`COPY_BYTES_PER_ROW_ALIGNMENT`/block 对齐沿用；tile 边缘留 gutter（§14.6）。
- **保底 mip** `mip_tail.rs::mip_tail_covers`：保证粗 mip 常驻 → 缓存未命中时的降细节回退（§14.7）。
- **时序/驱逐保护** `streamer.rs` 的 retention decay + eviction protection window → 直接用于**缓存失效摊销**（§14.5）。

关键：**着色缓存不是新子系统的新 ABI，而是给 VT 页加一个"可写 + 带 generation"的生命周期**。über 解包与四线响应核心(§3.5/§8)原样搬进对象空间 compute pass，**着色数学不变**。

### 14.3 四线 × 分离求值矩阵（视角无关项缓存，视角相关项屏幕空间）

解耦的物理前提：**视角无关项**（不依赖 view/half-vector）可缓存复用；**视角相关项**依赖观察方向，缓存需存方向性表示，成本/误差高。

**架构约束（本次重构定调，取代上一版的 `banding_sensitivity` 按页特判）**：缓存层只存**传递无关的入射辐射量**——入射辐照度 / 低频辐射（需要高光时加方向性 SH-L1/L2），**不存"已经过响应/传递的结果"**。所有响应与传递都搬到**采样期**：PBR 在采样期全分辨率乘 albedo·评估 BRDF，NPR 在采样期对缓存辐照度施加 ramp，自定义走契约。推论：

- **缓存对四线完全中立**：同一表面的缓存内容 PBR / NPR / 混合区域**共用同一份辐照度**，不按线分通道存不同"响应"（§14.3 旧表的分线只是"采样期各取所需"，不是缓存内容分叉）。
- **精度是单一规范编码的全局决定**，不存在按线 / 按材质的精度策略——`banding_sensitivity` 这类标志被删除（见 §14.8）。
- **albedo/材质细节不被摊销**：只有昂贵的光照被缓存按 mip 摊销，albedo/法线等高频细节仍在采样期全分辨率取——解耦着色的本意（省光照、不省细节）。

四条线（§3.5）在采样期各自的切分：

| 线 | 可缓存（对象空间，复用） | 屏幕空间（视角相关，不缓存或方向性缓存） | 高效/高质解法 |
|---|---|---|---|
| **PBR** | 入射辐照度 / GI、SSS 漫透低频项、emission（**albedo/base 不进缓存，采样期全分辨率乘入**） | GGX specular / coat 高光 / anisotropy（依赖 H 向量） | 缓存辐照度直接复用，采样期乘 albedo（反照率细节不糊）；高光项用**缓存辐照度 + 屏幕空间 BRDF 评估**（split-sum 式）；需缓存高光时存**方向性辐照度（SH-L1/L2 或主方向 lobe）** |
| **NPR** | toon ramp 的**光照量化输入**（N·L 带状化前的辐照度）、面阴影 SDF 采样、材质色 | 描边（屏幕空间几何）、风格化高光锐边（视角相关） | ramp 的"输入辐照度"视角无关 → 缓存；**量化曲线在采样期施加**（曲线是逐像素便宜的 LUT 查表，缓存连续量更稳、避免档边闪烁）；描边永远屏幕空间 |
| **混合** | 逐区域取 PBR/NPR 的可缓存项，按 illumination 遮罩 | 两线各自的视角相关项 | 缓存层按 `illumination` 分通道存；合成期按遮罩选择；**per-tile 分类(§8.3)把 Lit/Stylized 分波前**，缓存命中与否不破坏一致性 |
| **自定义** | 由自定义程序**声明**的"视角无关输出"（契约，§14.9） | 声明为视角相关的输出 | 自定义 WESL 片段实现采样期 `respond_custom()`（必）+ 可选 `shade_cacheable_aux()`（声明额外视角无关量）；默认只用共享入射辐照度，未实现则安全退化为屏幕空间 |

统一原则——**split evaluation + 传递无关缓存**：对象空间只缓存"传递无关的入射辐射量" + 时序复用；响应（albedo·BRDF / ramp / 自定义）与视角相关项全在采样期算；合成阶段相加。四线共享**同一份缓存内容**与同一 über 解包，差异只在采样期的响应函数——缓存层对四线中立，这是 PBR/NPR 精度能完全一致的根（§14.8）。

### 14.4 着色率管理（风险①的高性能解法）

问题：纹理空间若盲目全量重着，比屏幕空间更贵。解法 = **把 VT 的"按需 + 分级 + 预算"直接当着色率控制器**：

- **按需**：只着色 vis-buffer 反馈为**本帧可见**的对象空间页（复用 `feedback.rs` 的可见性→`PageDemand`）。不可见页不着色。
- **分级（天然 LOD）**：期望 mip 由屏幕投影面积定（`feedback.rs::mip_error`/`clamped_importance`）。远处/密集几何落到粗 mip → **一个粗 texel 覆盖多像素，overshading 被消除**（这是性能天花板的来源）。
- **预算（硬上限）**：每帧着色 texel 数由 `scheduler.rs` 贪心按**着色预算**（texel/字节/compute 时间）切；超预算的页**本帧不重着，继续采样上一帧缓存**（时序复用兜底）。预算是 pass 级 uniform，不进材质 permutation（与 §8.3 一致）。
- **优先级**：复用 `feedback.rs::SemanticWeights` 思路，给"着色需求"打分（屏幕重要度 × mip 紧迫度 × 失效紧迫度），高分先着。
- **VRS 协同**：缓存命中区域主 pass 几乎只做"采样 + 视角相关补项"，可叠加硬件 VRS 进一步降屏幕着色率。

效果：**着色总量 ≈ O(可见对象空间 texel at mip)**，与屏幕分辨率/过绘制解耦；密集几何、远景、高几何复杂场景收益最大。

### 14.5 缓存失效与时序摊销（风险②的高性能解法）

问题：光照/材质/动态变化时缓存过期；全量重着=退回逐帧全着。解法 = **细粒度失效 + 分帧摊销 + 时序累积**：

- **generation / epoch 失效**：每着色缓存页存一个 `shade_generation`（放 `indirection.rs` 页表 `w1` 保留低 8 位 + 页元数据）。失效源各自维护 epoch：
  - 光照 epoch（光源移动/强度变、天光变）；动态材质 epoch（材质参数动画）；几何 epoch（蒙皮/形变）。
  - 页的 `shade_generation` < 影响它的最大 epoch → 标 **`Stale`**（复用残留状态机新增态）。
- **局部失效，不全局**：只有**受影响的页**进 `Stale`（如只有被移动光源包围盒覆盖的对象空间页），其余命中不动。静态光 + 静态几何的页**永不重着**（最大收益场景）。
- **分帧重着（Lumen 式预算摊销）**：`Stale` 页进同一预算调度(§14.4)，按优先级**每帧只重着一部分**；重着前继续用旧缓存（短暂偏旧，视觉可接受）。重着紧迫度随 staleness 上升。
- **时序累积**：对象空间着色天然稳定（无屏幕空间抖动），重着结果与旧值做 **temporal blend**，高频光照变化下用历史平滑；配合主 pass TAA。
- **保守重着频率分层**：diffuse/GI 低频 → 低频重着；emission/快速动画 → 高频或直接走屏幕空间。频率是**每语义/每 archetype 可配**（§14.9）。

效果：**重着成本 ∝ 实际变化量**，而非场景规模；静态区零成本，动态区被预算 + 时序摊平，无档位跳变。

### 14.6 UV seam / 参数化（风险③的高质解法）

问题：纹理空间着色在 UV 接缝处出现裂缝/漏光。解法 = **Ptex 式 per-face tile + gutter，从参数化根上消除 seam**：

- **per-face / per-chart 缓存 tile**：着色缓存按**几何面片（或 chart）**分配 tile，而非共享全局 UV。借 Pixar **Ptex**：无显式全局 UV、无跨 chart seam；相邻面片的滤波通过**邻接表**在采样期跨 tile 取邻。
- **gutter（边缘外扩）**：每 tile 着色时多算 1–2 圈边缘 texel（`atlas.rs` tile 已有 block 对齐，预留 gutter 带），双线性/各向异性采样不越界、不漏缝。
- **mip 一致的 seam 处理**：粗 mip 的 gutter 同步生成，避免远处接缝重现。
- **退路**：对不便 per-face 参数化的资产（如导入的单 UV 网格），用**接缝感知滤波**（采样期检测 chart 边界，钳到同 chart）作为次优解。

效果：接缝在**生成期**解决（gutter + 邻接），采样期零特判或仅轻量钳制，视觉无缝。

### 14.7 缓存一致性与回退（风险④的高性能解法）

问题：页在"请求着色→着色完成→被驱逐"过程中，主 pass 可能采到未就绪/已失效页。解法 = **就绪位 + 粗 mip 保底 + 无锁双代**：

- **就绪/有效位**：页表 `w1` 保留位存 `valid` + `shade_generation`；主 pass 采样时若页 `!valid`，**回退到已驻留的更粗 mip**（`mip_tail.rs::mip_tail_covers` 保证粗 mip 常驻）→ 降细节而非裂帧，与 §7.1 距离 LOD 同手段。
- **着色与采样无锁解耦**：着色 pass 写入**新 slot**，完成后原子更新页表指向新 slot（generation 自增），主 pass 永远读到**一致的某一代**（旧代或新代，不读半写）。驱逐沿用 `scheduler.rs` 的 evict 顺序。
- **首触延迟（disocclusion）**：相机骤转/新物体入场导致大量页未着色 → 本帧这些像素**走屏幕空间 über 回退**（即普通 §8 路径），后台补着色，下帧起命中缓存。保证不卡顿、不黑块。
- **一致性校验**：对象空间缓存值可与屏幕空间直算做**抽样对拍**（复用 §11 双线框架的思路，CPU 金标准可在对象空间复算），作为 CI 回归。

效果：主 pass 永远有可用数据（新代/旧代/粗 mip/屏幕回退四级兜底），**无裂缝、无卡顿、无非确定黑块**。

### 14.8 内存与压缩

- **单一规范编码（四线共用一份，天然无带状）**：缓存只存传递无关的入射辐照度（§14.3），用一种**感知均匀的 HDR 编码**（log-luminance / PQ 式曲线，色度分量线性）——在整个 HDR 范围给出**均匀相对精度**。因为编码与下游响应无关、且感知均匀，任何采样期传递（PBR tonemap、NPR ramp、自定义）都**不会放大带状**：量化步长感知上恒定，无"陡区被压出台阶"的问题。于是**不再需要按线/按页的精度策略**（删除上一版的 `banding_sensitivity` 与 NPR 排除分支）——精度是这一个编码选择的全局结果，PBR/NPR 从源头一致。
- **有损压缩对四线一致（只看重着频率，不看线）**：GPU BC6H 作用在上述感知编码上，误差预算对所有消费者一致；是否压**只由页的重着频率/价值**决定（低频久驻页压、高频重着页不压），**与 PBR/NPR 无关**。因为缓存存的是感知均匀辐照度而非"响应结果"，BC6H 的误差同样不被 ramp 放大。
- **ramp 台阶的锐度不依赖缓存位深（架构保证）**：NPR 量化的"硬边"由 ramp LUT 的阈值定义，并在**采样期用解码辐照度的屏幕空间梯度做解析抗锯齿**（阈值交越处按 `fwidth` 平滑），因此台阶边缘清晰度由屏幕导数决定、**与缓存 bit 深度解耦**。这把"NPR 要高精度缓存"的需求从根上移除——缓存只要感知均匀，锐边在采样期生成。
- **预算即显存墙**：图集容量 = `pool.rs::PhysicalPagePool` capacity，按平台配置；弱平台调小预算 → 更多走屏幕空间回退（优雅降级，非崩溃）。
- **方向性缓存的代价**：若对高光启用 SH-L1 方向性缓存，字节成本 ×4（4 系数）→ 仅对高价值材质/archetype 开启（§14.9）。

### 14.9 易用性与作者契约（默认安全，opt-in 加速）

- **默认屏幕空间，archetype opt-in 解耦**：解耦着色是**性能优化开关**，不改作者心智模型。美术仍写 OpenPBR Surface(§4)；是否走对象空间缓存由 **archetype/材质标志**声明（如 `Skin/Foliage/静态建筑` 开，`快速动画/强视角相关` 关）。
- **自定义线的采样期响应契约**（§3.5 自定义线落点 / §16 附录A）：缓存只存传递无关入射辐照度，自定义程序只负责响应
  - `respond_custom(surface, inc: IncomingRadiance, aux, view) -> Color`（采样期施加响应，读共享入射辐照度，必实现）
  - `shade_cacheable_aux(surface, light_env) -> CustomAux`（**可选**：声明额外视角无关量进缓存，分通道不污染共享辐照度）
  - 不实现 `respond_custom` → 安全退化为屏幕空间 über（§8）；不实现 `shade_cacheable_aux` → 只用共享入射辐照度。
- **可观测性**：调试视图叠加"缓存命中率 / Stale 页 / 重着预算占用 / mip 分布"，美术/工程按场景调预算与重着频率。
- **零作者 seam 负担**：per-face tile + gutter(§14.6) 由系统处理，美术不手动排 UV gutter。

### 14.10 落地阶段与门禁（细化 §13 的 P3-a/b/c）

| 阶段 | 内容 | 门禁 |
|---|---|---|
| P3-a 地基 | **CPU 逻辑地基、独立 GPU atlas/write protocol、独立 shade page-table snapshot、per-face UV chart contract、邻页 gutter CPU contract、Material-VT source→atlas staging producer、独立 Material-VT GPU resource/lifecycle seam、source→residency→queue upload→completion publish producer 与材质主 bind group 5–8 接线已落地；Material-VT 有效页表消费已接入 `shading_resolve`**：`shading/texel_cache/` 提供稳定 key、请求预算、`Stale`/generation/epoch 状态机、active/staging 页表，以及 `submit_write`→completion proof→`complete_write` 发布协议；旧 active 槽位经 `publish_after` retired，只有 `reclaim_completed` 后才可复用，abort 对已提交写入同样延迟回收；epoch 切换时旧页保留到 publish 并按 GPU timeline 安全退役。`gpu/atlas.wgsl` 的真实 wgpu gate 覆盖多页隔离、越界 invocation、元数据失配与 atlas 边界；无 adapter 时安全跳过，`PRISM_REQUIRE_GPU=1` 时明确失败。`gpu/page_table.rs` 生成的是**独立的 P3 shade-cache page-table writer ABI**，不能当作普通材质 VT page table；`chart.rs` 从 `RenderShadingGeometry` 建立真实 per-face UV→local texel 映射，并拒绝非有限/退化 UV。`texture_streaming::atlas` 提供邻页/角页 gutter 构建与块压缩布局校验，缺邻页时边缘扩展、邻页到达后须重建相邻 tile。`material_vt_atlas` 从完整 mip-chain source snapshot 提取固定逻辑页、按驻留邻页生成实际 gutter，并输出 256-byte 行对齐 staging tile。`material/virtual_texture/` 提供专用 32-byte config、page-table/atlas/sampler resources、真实 queue write ranges 与 completion-gated publication/reclaim；材质 plugin 现在捕获主世界 CPU source，按稳定纹理 ID 和固定 atlas budget 生成确定性全源 residency，真实写入 page table/atlas/config 并在 queue completion 后发布 active snapshot；材质 texture rows 对有完整 source 的图像写入 VT identity，缺失或不兼容 source 明确回退 non-VT。`shading_resolve.wesl` 通过 `sample_texture_slot`→`material_vt_resolve` 读取 Material-VT page table/config/atlas/sampler。**独立 P3 shade-cache 的 resolve consumer 已接线**：production writer 暴露独立 lookup/page-table/resolve-page/chart-info/atlas 资源，自动 demand→page/job builder 生成确定性 page allocation、chart provenance 与 writer jobs；`shading_resolve` group 8 执行对象/材质/epoch/face/channel/chart-aware lookup、mip fallback、generation/epoch/atlas 校验，并只替换 diffuse indirect；specular 与视角相关路径仍走原 resolve。**尚未完成**：shade jobs 到 active page store 的完整生产 publication 生命周期、默认主 render pass 的端到端硬件门禁，以及 feedback 驱动粗 mip/失效/时序复用。Material-VT 与独立 shade-cache 使用不同页表/资源和 writer-consumer ABI，不可互相代替。 | 当前已覆盖命中/未命中、预算确定性、代际/epoch 隔离、无半写可见、未完成 GPU 写入不可发布、in-flight 槽位不复用、独立 page-table writer ABI、真实 per-face UV chart 校验、atlas write protocol、CPU gutter layout 与 source→atlas staging tile、VT source capture/registry、source→residency producer、真实 RenderQueue upload、completion-gated publish 单测、自动 shade demand→page/job 构建、resolve group 8 的 WESL 编译/链接与独立 consumer contract；仍待 active page-store 生产 publication、主 render pass 硬件 parity、feedback/失效/时序复用门禁 |
| P3-b 视角无关项 | 先缓存 diffuse/SSS/emission/GI 辐照度（PBR+NPR 可缓存项），高光走屏幕空间 split-sum | 与纯屏幕空间抽样对拍误差阈值；furnace 不回归 |
| P3-c 失效摊销 | generation/epoch 局部失效 + 分帧预算重着 + 时序累积 | 动态光场景帧时稳定、无档跳；staleness 上限 CI |
| P3-d seam/一致性 | per-face tile + gutter + 无锁双代 + disocclusion 屏幕回退 | seam 视觉零裂；骤转无黑块 CI |
| P3-e 四线/自定义契约 | NPR ramp 输入缓存、混合逐区域、自定义两段式契约 | 四线各自对拍 + 命中率/预算可观测 |
| P3-f 内存/压缩（可选） | BC6H 低频页压缩、方向性 SH 高光缓存（高价值材质） | 显存预算内；方向性误差阈值 |

> **历史修订记录（2026-10-13，已被后续状态覆盖）**：Material-VT feedback bridge 已从 visibility attachments 做异步 readback、generation 校验和 UV/导数 demand aggregation；之后 shade-cache 也增加了独立 page-table/atlas resolve consumer。当前未闭合边界见本节状态表：生产 page publication 生命周期及默认主 render pass 端到端硬件门禁。

> **P3-a production writer 历史记录**：writer 已具备 render-world extraction、geometry/light 校验、固定容量 GPU 写入与 completion 状态机；“无显式输入则 NoInput”描述的是该阶段的旧入口。后续自动 producer 修订已把经校验的 visibility demand 转成 page allocation/chart provenance/writer jobs；当前剩余不再是无 producer，而是生产 publication 生命周期及默认主帧端到端门禁，见下条与 §13.a。

> **P3-a 自动 producer 修订（2026-10-15，局部接线）**：经校验的 visibility `ShadeDemandRecord` 会生成确定性 page allocation、per-face chart provenance、lookup/page-table/resolve-page metadata 和 directional-light writer jobs；page-table 与 group 8 resolve 共享 page-size/chart/page lookup ABI。此项关闭了“无自动 producer/job builder”的旧缺口，但不等价于 active page store 的完整生产 publication，也不等价于主 render pass 真机 parity。
> **P3-a lookup/transaction 修订（2026-10-13，历史状态）**：`2e01fd6e0` 增加独立的 key-sorted shade-page lookup buffer（与物理 page table 分离），production writer 暴露 atlas/page-table/lookup/resolve-page/chart-info binding，`shading_resolve` group 8 接入 chart/page-size-aware lookup、mip fallback、generation/epoch/atlas proof，并在命中后只替换 diffuse indirect。此记录最初尚无自动 demand→job 构建；该缺口已由后续修订关闭。当前仍未闭合的是 shade jobs 到 active page store 的完整生产 publication，以及默认主帧硬件 parity，见 §13.a 与本表首行。

> **Atlas layout contract 修订**：`ShadeAtlasLayout` 现在以固定 tile extent 提供 row-major slot→atlas-origin 映射，`ShadePageTableRecord::from_handle` 只能从可寻址的 `ShadePageHandle` 构造 GPU record；越界 slot、零尺寸和不适配 tile 都明确拒绝，避免 producer 手写物理坐标。

> **Shade write transaction 修订（历史状态）**：`begin_shade_writes` 把 deterministic budget plan、residency ticket、store allocation、submit、completion proof 和 publish 组织成可回滚事务；prepare/submit 失败会恢复 requested/stale 状态，不会遗留永久 `Writing` 页面。此处“仍要求上游提供真实 page requests”描述的是当时的 API 边界；后续已接入 visibility demand→page/job 构建。当前未闭合边界是 active page-store 生产 publication 生命周期，而非 demand/job producer。

> **Visibility demand seam 修订（局部边界）**：`visibility_demand.rs` 提供显式 `UV + ddx/ddy + object/material/face + chart extent` 到 `ShadePageRequest` 的确定性转换，沿用 visibility LOD 公式并拒绝非有限输入。该函数本身是 producer seam；visibility feedback→`ShadeDemandRegistry`→自动 page/job builder 的连接另由后续接线提供。此局部链路不等于 active page store 的完整生产 publication 或主 render pass 端到端验收。
>
> **Material-VT feedback 精度修订（2026-10-13）**：`material/virtual_texture/feedback.rs` 现在按 visibility raster 写入的 `pack2x16unorm` barycentric 元数据，先恢复真实屏幕采样点，再复用 `prism_render_visibility` 的 DAIS 透视校正 barycentric 求解，同时得到透视正确的 UV、`ddx/ddy` 与 VT mip/page demand。这样避免把透视三角形误当 affine 三角形而造成错误缺页或过度请求；回归覆盖透视三角形、UV/导数和退化/缺 UV 拒绝路径。该修复只影响反馈 demand，不改变 VT ABI 或主渲染绑定。
>
> **P2-e 区域 illumination 修订（2026-10-16）**：逐区域 illumination 运行时首片已接入现有 production path。`MaterialTextureArrays` 只把实际已发布 `GpuImage` 的 generation 写入绑定表；visibility raster 与 `material_sample` 同时校验 texture/sampler index、generation 和 zero/unpublished sentinel，stale/越界/未发布 mask 回 sentinel，并继续扫描后续记录。classification 仅在 header 声明 `REGION_ILLUMINATION` 时消费 `metadata.z` 的 Lit/Stylized 选择，CPU `ShadingWorkPlan` 保持同一 fallback 语义；WESL 编译与定向 generation/分类门禁覆盖上述路径。

> **共享 readback 修订**：Material-VT feedback decode 同时填充 `ShadeDemandRegistry`，仅对 Lit/Stylized 的真实可见 face 生成请求；Unlit/Custom 不会伪造 view-independent shade page。readback 校验 offset/row pitch/尺寸乘法与 ID/metadata 范围，损坏数据会被丢弃而不触发渲染线程 panic。该 demand 现在有后续自动 page/job 构建消费，剩余 publication/主帧边界见 §13.a。

> **Shade demand provenance 修订**：registry 现在保留 `geometry_index + FaceChart + ShadePageRequest`，后续 job builder 可以使用真实 geometry/chart；directional-light selection 仍是独立显式策略，不会由 feedback 路径猜测。

**破坏性说明**：屏幕空间 über 路径（§8）**保留为缓存未命中/视角相关的回退路径**，不是并行栈，不维护旧着色 API；对象空间缓存是其上的加法 pass。弱平台关闭开关即纯 §8 路径。

### 14.11 风险 → 高性能/高质解决方案总表

| 风险 | 朴素做法的坑 | 本设计的解法 | 复用地基 |
|---|---|---|---|
| 纹理空间着色率失控 | 全量重着比屏幕还贵 | 按需(可见)+分级(mip 消 overshading)+预算(硬上限)+VRS 协同 | `feedback.rs`/`scheduler.rs` |
| 缓存失效（光照/动态变化） | 全量重着退回逐帧全着 | generation/epoch 局部失效 + 分帧预算摊销 + 时序累积 + 频率分层 | `streamer.rs` decay/保护窗 |
| UV seam 裂缝/漏光 | 采样期特判昂贵且不彻底 | Ptex 式 per-face tile + gutter 生成期消缝 + 邻接采样 | `atlas.rs` tile/对齐 |
| 缓存一致性（半写/未就绪） | 裂帧/黑块/非确定 | valid 位 + 无锁双代 generation + 粗 mip 保底 + disocclusion 屏幕回退 | `indirection.rs` w1/`mip_tail.rs` |
| 视角相关项不可缓存 | 强缓存高光→拖影/错误 | split evaluation：视角无关缓存 + 视角相关屏幕空间；需要时方向性 SH 缓存 | §3.5 四线 + §8 über |
| 显存压力 | 图集爆显存 | HDR 紧凑格式 + 低频页 BC6H + 预算即墙 + 弱平台回退屏幕空间 | `pool.rs` capacity |
| 作者复杂度上升 | 美术要懂缓存/UV gutter | 默认屏幕空间、archetype opt-in、自定义两段式契约、seam 系统托管 | §4 archetype/§3.5 |

效果小结：**性能**上消除 overshading + 按 mip/变化量摊销，密集/远景/静态光场景拿到天花板；**效果**上 split evaluation + 方向性缓存保高光正确、Ptex gutter 消缝、时序累积抗抖；**易用**上默认安全、opt-in 加速、seam 托管。整条路**复用 `texture_streaming` 全部地基**，是加法 pass，不引入并行着色栈，不保留旧着色 API。

---

## 15. 风险与回退

| 风险 | 缓解 |
|---|---|
| **permutation 爆炸**（无全局硬顶的主要代价） | 内容哈希去重 + archetype 聚类 + 按需异步编译 + 全瓣 über 回退 PSO 兜底（§8.4）；CI 预热缓存 |
| 冷 permutation 首帧回退略贵 | über 回退正确但稍慢，后台编译完切换；可对热门 archetype 预编译 |
| 多散射补偿与 WESL twin 对不齐 | furnace CI + 查表字节对拍 |
| VT 缺页抖动 | 回退到已驻留高 mip（降细节不卡顿）；复用现有 residency 优先级 |
| 采样缩放在低档出现噪点 | 配合 TAA/时序累积；缩放曲线可调 |
| 变长 über 解包边界错误 | CPU/WESL twin 双线对拍覆盖变长路径（布局逐字节、算术 ≤1 ULP） |
| 破坏性 ABI 迁移面大 | 一次性迁移 + WESL twin 对拍兜底,分阶段 P0→P2 |
| 解耦着色缓存失效/一致性（P3） | 作为独立子系统推进；首期只缓存视角无关项，高光仍屏幕空间；光照/动态变化触发页重算 + 时序复用兜底 |
| 运行时动态通道破坏确定性/双线对拍（§17.1） | 动态轴限定为少量解析式调制（无分支爆炸）；调制函数 CPU/WESL 双实现字节对拍；动态段进 ABI 显式声明，不走隐式状态 |
| 原理化分层 BSDF parity 覆盖不足（§17.2） | 扩展 `reference_pt_adapter` 的受支持输入与图像级门禁；不重复实现已落地的 coat/base 能量耦合公式 |
| 光谱提升实时成本过高（§17.3） | 严格限定 RT twin / 离线参考，不进实时主线；实时仍 RGB，光谱仅作对拍基准与色散高保真分支 |
| 随机单瓣采样低档噪点（§17.4） | blue-noise + TAA/时序累积；采样档可调；仅对贵瓣启用，廉价瓣仍确定性求和 |
| OpenPBR 上游演进与扩展位撞车（§4.5） | 规范核心区/扩展区位段隔离；上游新字段只进核心区并过合规门禁；私有瓣永不占核心区位段 |
| PCM response-mode 分类注册化动热路径（§5.2） | 类数仅烘焙期注册、运行时查固定表（非动态分支）；单独立项，用 §11 对拍 + occupancy 回归守住波前一致性（§8.5） |
| PCM 九类 hook ABI 面大、前期设计重（§5） | 分阶段：P1 先 lobe/channel，其余八类 P2+ 逐类接入；每类 hook 签名类型化，受限 Rust 瓣由 `proc-macro` 产 WESL、金标准即原生 Rust，自动双线对拍 |
| 扩展能力在弱平台不满足（§5.3） | 能力协商在烘焙/加载期完成：required 不满足显式报错、used 不满足 graceful ignore 投影回变体；特化结果烘焙期可枚举可 CI |

---

## 16. 附录 A：关键数据结构草案

```rust
// ir.rs —— 删除 MAX_CLOSURE_SLAB_DEPTH / ClosureSlabTooDeep / slab_depth / MAX_MATERIAL_TEXTURES
// 运行时无闭包图；烘焙产物是单一开放 über（变长，瓣集按声明）
pub struct BakedMaterial {
    pub surface: SurfaceParameterBlock,  // 变长 OpenPBR Surface über 块（§4.4 全字段，无 7 瓣上限）
    pub lobe_mask: LobeMask,             // 开放位掩码，驱动静态置换与变长解包
    pub features: MaterialFeatureFlags,
    pub render_class: MaterialRenderClass,
    pub illumination: Illumination,
    pub vt_pages: Vec<VtPageRef>,        // 取代固定 8 纹理槽，数量不限
    pub specialization: SpecializationId,// illumination/closure_mask/render_class（无 tier/MAX）
}

// bake.rs —— 烘焙期分层混合（同参数化 lerp，无损；离线、可预览；任意层数）
// 权重 = coverage × mask 采样，统一过 sanitize_weight（非有限 / 非正 ⇒ 0）
pub fn bake_layer_stack(
    layers: &[SurfaceParameterBlock], // 已投影的分层块（LayerParams::into_block）
    weights: &[f32],                  // 每层一个权重，与 layers 平行
) -> (SurfaceParameterBlock, LobeMask);

// 作者侧外壳：持有分层块 + 复用的权重 scratch（逐纹素零分配）
pub struct LayerStack { /* .. */ }
impl LayerStack {
    pub fn bake_texel<M: MaskSource + ?Sized>(&mut self, shade: &M, texel: TexelCoord)
        -> (SurfaceParameterBlock, LobeMask);
    pub fn bake_page<M: MaskSource + ?Sized>(
        &mut self, shade: &M, size: [u32; 2],
        emit: impl FnMut(u32, u32, SurfaceParameterBlock), // 行主序回吐，落点由调用方定
    ) -> PageBake;                        // { mask: 页内并集, uniform, uncovered_texels }
}
```

```rust
// 目标布局草案；当前代码的 MATERIAL_ABI_VERSION = 6。
// 当前已有 Material-VT source capture、受限 residency producer、page-table/
// atlas/config/sampler 上传与 completion-gated publish；typed demand aggregation
// 可驱动 shared streamer 的 partial residency；主 render/visibility feedback
// readback 已接线，production shader parity 已覆盖 bind-group 级真实 GPU wrapper，
// 但完整主 render pass 端到端门禁与非 bindless 直接纹理路径仍需后续补齐。
pub const MATERIAL_ABI_VERSION: u32 = 6;

#[repr(C)]
pub struct GpuMaterialHeader {
    pub generation: u32, pub revision: u32,
    pub illumination: u32, pub render_class: u32,
    pub feature_flags: u32, pub closure_mask: u32,
    pub parameter_offset: u32, pub parameter_size: u32, // 单一变长 über 块（长度随瓣集）
    pub vt_page_offset: u32, pub vt_page_count: u32,     // 取代 texture_offset/count，数量不限
    pub sampler_offset: u32, pub sampler_count: u32,
    pub custom_program: u32, pub is_active: u32,          // `active` 是 WGSL 保留字
    pub material_epoch_low: u32, pub material_epoch_high: u32,
    pub specialization_low: u32, pub specialization_high: u32,
    pub lobe_mask: u32,                                  // 开放位掩码
    // PCM 扩展摘要（§5.3/§8.2）：`used`/`required` 各 32 位，覆盖 64 个注册槽位
    pub extensions_used_low: u32, pub extensions_used_high: u32,
    pub extensions_required_low: u32, pub extensions_required_high: u32,
}
```

```rust
// === 解耦着色数据结构（§14 落点，P3；全部复用 texture_streaming 地基，加法）===

// residency.rs —— 残留状态机新增 Stale 态（已驻留但光照/材质/几何过期需重着）
// 原: NotResident -> Requested -> Resident
pub enum PageResidency {
    NotResident,
    Requested,
    Resident,
    Stale,          // 新增：缓存命中仍可采样，但进重着队列（§14.5）
}

// indirection.rs —— 页表项 w1 的保留低 8 位用作着色缓存元数据（零额外带宽，§14.2/14.7）
// w1 = (mip << 24) | (layer << 8) | shade_meta8
//   shade_meta8: bit0   = valid（本页着色结果已就绪，可采样）
//                bit1   = generation_parity（无锁双代，避免半写撕裂）
//                bit2..7= shade_generation 低位（粗判 Stale；细判在页元数据）
pub const SHADE_VALID_BIT: u32 = 1 << 0;
pub const SHADE_GEN_PARITY_BIT: u32 = 1 << 1;

// 着色缓存页元数据（与 VT 页一一对应，不新建 ABI，仅给页加生命周期）
pub struct ShadePageMeta {
    pub shade_generation: u32,   // 本页着色时各失效源 epoch 的快照（§14.5）
    pub last_shaded_frame: u32,  // 时序摊销/驱逐保护窗（复用 streamer.rs decay）
    pub residency: PageResidency,
}

// 失效源 epoch：页的 shade_generation < 影响它的最大 epoch -> 标 Stale（局部，不全局）
pub struct ShadeEpochs {
    pub lighting_epoch: u32,     // 光源移动/强度/天光变
    pub material_epoch: u32,     // 材质参数动画
    pub geometry_epoch: u32,     // 蒙皮/形变
}
```

```rust
// scheduler.rs —— 着色需求表与着色计划（复用贪心按预算调度，预算是 pass 级 uniform，不进 permutation）
pub struct ShadeResidencyTable {
    pub demands: Vec<ShadeDemand>,   // 本帧可见对象空间页的着色需求（来自 vis-buffer feedback）
}

pub struct ShadeDemand {
    pub page: VtPageRef,
    pub desired_mip: u8,             // 由屏幕投影面积定（feedback.rs::mip_error）—— 天然 LOD/消 overshading
    pub priority: u32,              // 屏幕重要度 × mip 紧迫度 × staleness（复用 SemanticWeights 思路）
    pub stale: bool,
}

// 复用 StreamingPlan 的结构语义：本帧要着色的页 + 要驱逐的页，受着色预算（texel/字节/compute 时间）硬切
pub struct ShadePlan {
    pub to_shade: Vec<VtPageRef>,    // 超预算的页本帧不重着，继续采样上一帧缓存（时序复用兜底，§14.4）
    pub to_evict: Vec<VtPageRef>,
    pub shade_budget_texels: u32,    // pass 级 uniform
}
```

```rust
// === 传递无关着色缓存：规范编码（v9/v10 定调，§14.3/§14.8）===
// 缓存只存"视角无关的入射辐射量"，不存任何已响应/已传递的结果。
// 四线（PBR/NPR/混合/自定义）共用同一份内容；精度是这一个编码的全局结果，无按线/按页策略。

// 单一规范编码：感知均匀 HDR（log-luminance / PQ 式亮度曲线，色度分量线性）。
// 在整个 HDR 范围给出均匀相对精度 → 任何采样期传递都不放大带状（§14.8）。
pub enum ShadeCacheEncoding {
    // 基础（必存，四线中立）：聚合入射辐照度（漫反射/GI/SSS 低频/emission）
    IrradiancePerceptualHdr,            // R=感知编码亮度, G/B=色度(线性)
    // 可选：方向性入射辐射，支持采样期高光 BRDF 评估（高价值材质才开，§14.9）
    DirectionalSh { bands: u8 },        // 1 或 2 阶 SH；字节 ×(系数数)
}

// 着色缓存页负载：共享入射辐照度常驻；方向性 / 自定义 aux 分通道，不混进共享内容
pub struct ShadeCachePagePayload {
    pub incoming: ShadeCacheEncoding,   // 四线中立，必存（唯一被按 mip 摊销的量）
    pub directional_words: u32,         // 可选高光方向性 SH 的字长，0 = 不存
    pub custom_aux_offset: u32,         // 自定义线声明的额外视角无关量（可选，分通道，不污染共享）
    pub custom_aux_words: u32,
    pub shade_generation: u32,          // 失效源 epoch 快照（§14.5），粗判 Stale
    // 注意：albedo/法线等高频细节【不在此】—— 采样期全分辨率取（省光照，不省细节，§14.3）
}
```

```wgsl
// === 采样期响应：四线统一入口（v9/v10，取代旧 CachedResponse 两段式契约）===
// 缓存读出的是"传递无关的入射辐射量"，不是任何线的"响应结果"。
// 响应/传递（albedo·BRDF / ramp / 自定义）一律在采样期施加 → 四线精度从源头一致。

// 视角无关入射辐射量（阶段 1 产物；由引擎光照积分写入，与材质线无关）
struct IncomingRadiance {
    irradiance: vec3<f32>,              // 解码后的入射辐照度（感知编码在存取两侧，中间线性）
    dir_sh: array<vec3<f32>, 4>,        // 可选方向性（SH-L1=4 系数），has_sh=false 时忽略
    has_sh: bool,
}

// 阶段 2：采样期四线统一响应入口。读共享入射辐照度 + 采样期全分辨率细节 + 视角 → 颜色
fn respond(surface: Surface, inc: IncomingRadiance, view: View) -> vec4<f32>;
//   PBR : 全分辨率乘 albedo·评估 BRDF；高光用 inc.dir_sh / split-sum（视角相关在此算）
//   NPR : 对 inc.irradiance 施 ramp LUT；阈值交越处用 fwidth 做解析抗锯齿（锐边与缓存位深解耦，§14.8）
//   混合: 按 illumination 遮罩在采样期选 PBR/NPR 响应（缓存不分叉）
//   自定义: 走下方 custom 契约

// 自定义线（可选额外缓存视角无关量；最简情形只实现 respond_custom，直接用共享入射辐照度）
fn shade_cacheable_aux(surface: Surface, light_env: LightEnv) -> CustomAux;        // 可选：额外视角无关量进缓存
fn respond_custom(surface: Surface, inc: IncomingRadiance, aux: CustomAux, view: View) -> vec4<f32>;
//   不实现 cacheable_aux → 只用共享入射辐照度；不实现 respond_custom → 安全退化为屏幕空间 über（§8）

// 四线共享：主 pass 命中缓存 → respond() 合成；未命中/首触 → §8 über 屏幕空间回退（同一执行路径，§8.5；非并行栈）
```


---

## 17. 设计升级方向（在不违反"确定性 / 无硬顶 / 无塌缩 / 四线正交 / 无 AI"前提下的演进）

以下为对现设计的可选升级，均保持"经典、解析、可对拍"，不引入 AI/ML/神经网络。按收益/成本给出优先级建议（见各节末）。

### 17.1 运行时动态参数通道（打破"全烘焙"的刚性）

现设计把一切固化进烘焙 über（§6），对**静态材质**最优，但对"同一材质需随运行时状态连续变化"的场景（**湿度 wetness、积雪 snow、战损 damage、溶解 dissolve、生长**）过于刚性——这些轴若靠"每状态烘一份"会 permutation 爆炸，靠纹理 blend 又丢物理。

**升级**：在烘焙静态 über 之外，开一条**少量**（建议 ≤4）**运行时动态轴**，运行时按解析式调制既有 über 字段（如 wetness 降 roughness/升 specular/压暗 base_color、snow 叠加白 base + 高 roughness 顶面瓣、dissolve 驱动 alpha + 自发光边）。关键约束：动态轴是**解析式调制**（无分支爆炸、无逐像素预算），调制函数 CPU/WESL 双实现对拍，动态段在 ABI header 显式声明（P2-g）。这保留"无塌缩/确定性"，只是把"输入"从纯静态扩成"静态 + 少量解析动态"。

**已落地（P2-g 全链，见 §13.a）**：动态段 = `GpuMaterialHeader` 的 4 个 word（`dynamic_wetness/snow/damage/dissolve`，各为 `f32` 位播；92→108 B）。这是 header 里**唯一**会被运行时改写的部分：写这四个 word + 标记该行 dirty 即可重传，**不重发布** record、不 bump `generation`（可见性缓冲的校验依然成立）、不触碰编译期置换。`DynamicChannels::to_words()` 是运行时状态的契约执行点：非有限值变惰性、其余钳到 `[0,1]`，于是着色侧可以**无 per-channel `is_nan`** 地直接消费。

- **四轴的确切语义（固定顺序 `wetness → snow → damage → dissolve`，写在类型与模块注释里，不是口号）**：`wetness` 压暗 base（水填孔隙，漫散射变成表面反射）、`diffuse_roughness → 0`、高光更紧（film 比基底更光滑）、界面 IOR 趋向水（1.333）、fuzz 被压平；`snow` 把 base 推向冷白 (0.95,0.97,1.0)、金属度归零、两种粗糙度趋向 0.9、留一点颗粒 sheen；`damage` 压暗、按 0.6 破坏金属界面、向 1 粗糙化并**把 coat 打开**；`dissolve` 见下。
- **端点精确**：`dyn_mix` 特意写成 `a*(1−t) + b*t` 而**不是** WESL 内建 `mix`（后者是 `a + (b−a)*t`，在 `t == 1` 不精确）。满雪必须**就是**雪的 albedo、满战损必须**就是**崩坏的粗糙度，所以两端点逐位精确，且 CPU/WESL 两侧表达式逐字相同。
- **dissolve 的两半分工**：GPU 的 `SurfaceSample` 里**根本没有** opacity 字段（着色 resolve 产出辐亮度，不产出覆盖度），所以"剪掉覆盖度"这一半落在**消费 alpha 的 pass**：`dynamic_mask.wesl` 的 `dyn_dissolve_coverage`，被 `opaque.wesl`（alpha test）与 `transparent.wesl`（OIT blend）乘进 alpha；"点亮切线"这一半留在 `dynamic.wesl`，且用的**是同一个 coverage 值**的互补峰 —— 于是可见边缘与覆盖边缘不可能对不上。切线颜色取材质**自己的 emission**：作者写什么颜色就是什么边缘色；不写 emission 的材质就是干净的切口、没有边（不做无中生有的硬编码颜色）。
- **蒙版是程序化的**：`dyn_dissolve_mask` 对**量化后的表面单元**做哈希（与 glint 种子同一套 hash 链），因此不需要作者画蒙版、不需要额外 binding、亚单元运动下不闪烁，且两条线逐位一致。`transparent.wesl` 为此把网格 UV 作为 inter-stage varying 带上（**不是**顶点缓冲布局变更），无 UV 网格退化为常量单元（读作"整材质淡出"，绝不会是垃圾）。

> 优先级：**高**。覆盖大量实际美术诉求，成本可控（解析调制 + 显式 ABI 段）。

### 17.2 原理化分层 BSDF（coat/base 能量耦合，已实现；parity 继续扩展）

物理上 **coat 之下的 base 应收到 coat 透射后的能量**（coat 反射掉的不再喂 base），且 coat 吸收会使底色变暗（`coat_darkening`）。本节的实时核心语义已落地，不再是“现有 über 倾向纯瓣求和”的待实现提案。

**实现与现存边界**：实时 CPU/WESL 已使用 coat Fresnel 两程/闭式 slab 透射进行 base 能量耦合，并由 `coat_darkening` 统一处理 reflective base 与 transmission substrate；GPU resolve 有定向 readback 证据。path-traced `reference_pt` 已实现独立的 base/EON、metallic/specular、transmission、clearcoat/darkening、sheen、subsurface、thin-film/iridescence、glint 响应，以及 `evaluate_path` 和五类 proposal 的混合 `sample/pdf`；`ReferencePtMaterialAdapter` 在活动瓣不止 clearcoat/diffuse 时会构造 `Bsdf::OpenPbr`，而不是静默退回 Lambert。旧 clearcoat-only 16×16 fixture 与新增 OpenPBR 多瓣 CPU golden 矩阵、sample/pdf/transport consistency、固定多 bounce reference image golden 已分别通过（核验文档 §7.21.2），但这不是 realtime GPU ↔ reference image parity。adapter 明确拒绝 anisotropy/anisotropy_rotation、非零 coat normal/tangent/coat roughness anisotropy、normal variance、非法 finite/range 参数；emission、geometry opacity、AO 独立保存而不混入 BRDF，不代表其与 realtime GPU 主链已完成 parity。纹理/动态通道/真实材质提取、GPU/backend/cross-adapter parity 与完整生产 integrator 组合仍未验收。局部 CPU/reference 切片不等于全材质生产闭环，不支持输入继续 fail-closed，不能静默丢字段。

> 当前状态：核心分层语义已实现；P2-h 剩余是 parity 覆盖和场景级验证，不是待定公式或待建 path-traced reference。

### 17.3 光谱提升（hero-wavelength，仅 RT twin / 离线参考）

RGB 渲染在**强色散、薄膜虹彩、荧光**下与真值有偏差。全实时转光谱成本过高，且与现 RGB 主线/对拍冲突。

**升级**：在**离线/RT twin**（光线追踪对照线）引入 **hero-wavelength 光谱提升**——把 RGB 反照率提升为光谱、按 hero 波长采样，作为"色散/薄膜/荧光"的**高保真对拍基准**。实时主线仍 RGB；光谱仅跑在 RT-only 分支（P3-d）。这给 thin_film（§10）、dispersion 一个真值标尺，不冲击实时确定性。

> 优先级：**中**。价值集中在高保真离线对拍，不影响实时主线；工程上是独立 RT 分支。

### 17.4 随机单瓣采样（blue-noise，摊销贵瓣）

多瓣材质"每像素全瓣求和"在瓣数增长时线性变贵。

**升级**：对**贵瓣**（SSS/透射/多散射）按预算做**随机单瓣采样**——每像素按瓣权重用 **blue-noise** 概率选 1 个贵瓣求值，配合 TAA/时序累积收敛。廉价瓣（diffuse/specular）仍确定性求和。采样档可调（P3-e），低档靠 blue-noise + TAA 控噪。这是"降采样质量"而非"塌缩瓣集"，不违反无塌缩（瓣集不变，只变采样策略）。

> 优先级：**中**。对高瓣数材质的性能上限有用，但依赖 TAA、需控噪，列为可选性能档。

**已落地（P3-e 前置：贵瓣的两种摊销形态，见 §13.a）**：把"贵瓣按预算随机选瓣 + TAA"接到真实着色路径时，实测暴露了一个设计错误，值得写进文档：**贵瓣不是一种东西，摊销方式也不同**。
- **加性贵瓣**（测量 BRDF：`表面 = 解析高光 + w·表驱动项`）用经典单样本估计——按权重概率选一个、乘 `1/p`。加性项非负，所以 `1/p` 只会放大正值，绝不会产生负辐亮度。
- **混合型贵瓣**（glint：`高光 = mix(光滑, 离散, w)`）**不能**这么做：`1/p` 缩放的是带符号的 delta，一旦 `p < 1` 就可能把混合后的 NDF 拉成负数——本机实测得到 `[-10.19, -6.11, -2.04]` 的负辐亮度。正确做法是认识到**混合权重本身就是要采样的概率**：以概率 `w` 取离散状态、否则取光滑状态，**不做任何缩放**。于是期望恒等于原混合（无偏）、单次求值恒为非负 NDF、方差恰是混合本身的方差（由 TAA 收敛；`LobeSamplingPolicy::temporal_accumulation_frames` 给的正是收敛帧数）。
- 该状态由 `SurfaceSample::glint_state` 承载，默认 `GLINT_STATE_AUTHORED = -1.0` 表示"未采样，用作者权重"，因而是**逐位恒等**；两条线（`lighting.rs` / `brdf.wesl`）语义同构。**接线已落地**：`select_expensive_lobe_factors`（CPU）/ `ls_select_expensive_lobe_factors`（WESL）按策略产出一对因子——glint 的**混合状态**与加性组的 **1/p 因子**；解析器把它们喂进两条积分器（`resolve_pixel` 的 `lit_surface.glint_state` + measured 项的门控 / `shading_resolve.wesl` 同一处），画质与帧序号经 **pass immediate** 下发（`PrismShadingSettings::shading_quality` + `frame_index` → `GpuShadingResolveParams::max_full_lobes`/`frame_index`，策略在 Rust 侧**只推导一次**再作为**一个 word** 进 shader，两边不可能对画质档各说各话）。**TAA 收敛门禁**（CPU 端到端）：`Low` 档下 512 帧中过半与全质量不同，而其均值收敛到全质量值 12% 内——这正是"无偏 + 方差由 TAA 收敛"的可执行证据。**真机对拍已落地**（`prism_render_material_gpu/tests/lobe_sampler_gpu_parity.rs`：288 个用例 = 3 档预算 × 6 组权重 × 4 像素 × 4 帧，从出货 `lobe_sampling.wesl` 抽源码编译，逐例断言**蓝噪声抽样、混合状态判决与加性因子都与 CPU 逐位相同**——抽样是**判决**而非量值，任何序列/步长/`select` 参数顺序漂移都会悄悄改变每像素评哪个瓣，而均值看上去仍然合理，所以这条门禁要求逐位相等；用例同时覆盖 `u32::MAX` 档位词与两个贵瓣都活的组合）。

### 17.5 自描述 schema：PCM 的单一声明源与全链路代码生成（深化设计）

今天 lobe 的字段布局、位掩码、置换 key、默认值、合法区间分散在 Rust（`surface.rs`/`record.rs`）、WESL（`material_unpack.wesl`/`material_classification.wesl`/`material_sample.wesl`）、CPU 金标准（`prism_render_shading`）、文档字段表（§4.4）、合规枚举（§4.5）**六处各自手写**；补一个瓣要六处同步改，任一处漂移就是一个 CPU/GPU 不对拍或合规漏判的隐性 bug。§5.1/§5.4 已把它定调为"所有 kind 的 manifest 格式 = §17.5"并反复依赖——本节把这块从一句方向**补成那条被依赖的主干**：**一个声明式 schema 作为 PCM 的唯一真相源，六处产物全部编译期代码生成**。这是"开放词汇表"从"能扩"跃迁到"易扩且结构上不出错"的关键基建，也是 §11 双线对拍从"手工维护两份"升级为"同源生成、字节一致是构造性结果"的根因。

#### 17.5.1 对标与借鉴（取其形，去其短）

| 来源 | 借鉴点 | 去其短 |
|---|---|---|
| **USD `Sdr`/`Ndr` 着色定义注册** | 着色节点的输入/输出/元数据**自描述、可查询、可注册** | 运行时查询；我们在烘焙期蒸发为常量 |
| **MaterialX `nodedef`** | 声明式节点接口 + 版本 + 命名空间，天然对接 §4 作者层 | 仅描述接口不生成运行时布局；我们延伸到位级 codegen |
| **LLVM TableGen** | 声明式 record → **多后端** codegen（一个源出多目标）的范式本体 | 领域是指令选择；我们把范式搬到瓣/能力布局 |
| **glTF KHR + JSON Schema** | 注册表 + 校验 + `namespace` + 向后兼容的扩展治理 | 纯数据交换；我们加编译期布局与特化 |
| **FlatBuffers / Cap'n Proto** | schema → **确定性二进制布局** codegen，跨语言零漂移 | 通用序列化；我们绑定 ABI v6 位段与置换 key |
| **Slang reflection / UE `FShaderParametersMetadata`** | CPU↔GPU 参数布局**单源绑定**，杜绝两侧手对 offset | 偏运行时反射/宏；我们编译期一次性生成、运行时零反射 |

一句话取舍：**取"自描述 + 单源多后端 codegen + 命名空间治理"，去"运行时反射/查询"**——所有生成与校验落在烘焙/加载期（§5.2），运行时只剩已特化好的那份 WESL，零反射、零注册表查询。

#### 17.5.2 schema 内容模型（声明什么）

schema 是 §5.4 manifest 的**字段级完整形态**：manifest 描述一条能力的身份/归属/kind，schema 进一步描述该能力**每个字段**的布局与契约。每字段一条声明 record：

```toml
# 示意：KHR coat 瓣的一个字段声明（声明式，无行为代码）
[[lobe.KHR_coat.field]]
name          = "coat_roughness"
type          = "f16"            # 类型 -> 位宽/打包规则由类型表派生
bit_region    = "KHR"           # 位区分区键 = namespace（§5.4）
pack_slot     = 3               # registry_slot 内的稳定偏移，永不回收
spec_subfield = "closure_mask"  # 贡献的 SpecializationId 子区（§8.1）
consumed_by   = ["unpack", "sample"]   # §8.5 哪些步骤消费
default       = 0.0
valid         = "0.0..=1.0"     # 合法性谓词 -> 校验 + 调试断言
energy_policy = "coupled"       # 对接 §17.2 分层能量预算
view          = "invariant"     # §14.3 视角无关 -> 可进对象空间缓存
```

字段维度覆盖：**名/类型/位宽/位区(=namespace)/打包偏移/贡献的 SpecializationId 子区/§8.5 消费步骤/默认值/合法谓词/能量策略/视角相关性/调试视图绑定/金标准绑定**；lobe record 另外声明它拥有的 **closure 分类桶**（`closure` 名，分类侧解析，未知名字构建期报错），channel/response_mode/cache_aux record 声明 header 常驻身份与运行时映射（word/slot、illumination、caps、view-dependence），`[[identity_extension]]` 声明 bake/pass-time kind 的身份/归属/caps/view-dependence（零 header 槽）。schema 之于 PCM 的九类 kind 一视同仁——lobe 声明字段与分类链接，provider 声明页格式，composite 声明 pass I/O，response-mode 声明分类 class 条目，皆同构。

#### 17.5.3 codegen 管线（从一个源生成什么）

schema → **一个确定性纯函数** → 六处产物，全部编译期生成、运行时蒸发：

| # | 生成目标 | 取代今天的手写处 | 锚点 |
|---|---|---|---|
| ① | Rust 解包/打包布局 | `surface.rs` / `record.rs` 手写 offset | surface.rs:153 |
| ② | WESL 解包/分类/采样布局 | `material_unpack`/`classification`/`sample.wesl` | §8.5 步骤1/2/3 |
| ③ | CPU 金标准布局 | `prism_render_shading` 手写镜像 | §11 |
| ④ | 内建调试视图字段表 | §4.6 调试视图逐字段手列 | §4.6 |
| ⑤ | 文档字段表 + 合规枚举 | §4.4 字段表 / §4.5 OpenPBR 枚举 | §4.4/§4.5 |
| ⑥ | 校验谓词（三约束可机检） | §4.5 人工审读约定 | §4.5 |

关键红利：② 与 ③ **同源生成** → §11 的"CPU 金标准 vs WESL twin 字节级一致"从"人工维护两份、靠对拍测试兜底"升级为**构造性保证**（同一 schema 过同一 codegen，布局字节相同是编译期事实，对拍测试退化为冗余防线而非唯一防线）。⑥ 让 §4.5 三约束（合规对拍/位区隔离/向下投影）从"人工审读"变为"CI 枚举字段即可守门"，与 §5.4 的字段谓词闭环。

#### 17.5.4 不变量守恒（逐条）

| 不变量 | schema+codegen 如何守 |
|---|---|
| **无 AI** | 纯声明式数据 + 确定性 codegen，经典元编程，无任何学习/推断 |
| **无全局硬顶** | schema 无 `MAX_*`；位区按 `namespace` 分区增长，位宽是每材质编译期常量，不是全局天花板 |
| **确定性 + 双线** | 单源过纯函数 codegen -> 两线布局字节同构（§17.5.3 红利），drift 这一 bug 类被结构性消灭 |
| **无塌缩** | schema 描述瓣集布局，不改求值；降级仍只改输入（§7） |
| **四线正交** | schema 以位区/消费步骤描述正交响应，不生成"第二条管线"（§8.5 单路径） |
| **烘焙期单态化** | codegen + 静态特化全在烘焙期；运行时零反射、零注册表查询（§5.2 红线） |
| **每材质静态特化** | 生成的布局按 `lobe_mask` 在烘焙期切片，未用字段编译掉（无损） |

#### 17.5.5 边界：schema 管布局与契约，不管任意数学（诚实划界）

schema **只声明布局 + 元数据 + 契约**（在哪、多宽、谁消费、合法区间、能量/视角策略），**不表达瓣的求值数学**——后者仍写在 §5.4 的类型化 hook（受限 Rust 瓣或逃生口 WESL，§5.4.1）里。这条界必须清楚：把任意数学塞进 schema 会让它退化成又一门图灵完备语言，既难确定性对拍又难 codegen。schema 负责"字段契约 + 全链路布局同步"，hook 负责"行为"，二者各司其职——这正是 USD `Sdr`（描述接口）与着色实现分离的取舍。

#### 17.5.6 五维度

- **性能**：运行时**零成本**——codegen 与校验全在烘焙期蒸发，生成的是最优打包布局 + 每材质单态化 WESL（§5.2）；顺带消灭"手写 offset 错位导致的隐性慢路径/错解包"。
- **效果**：不直接改画质，但消灭 CPU/GPU 布局漂移这一**正确性 bug 类**；并因补瓣成本骤降，间接加速 §17.2 分层能量、§17.6 glint/测量瓣等画质项的落地迭代。
- **易用**：补瓣/补能力 = 改一条 schema record + 重新生成，不再六处手对；作者/工程看到的字段表、调试视图、文档**自动同源**，无"文档与实现不符"。
- **易扩展**：这是**开放词汇表的放大器**——§5 把"9 扩展点扩到 10/20"落为"注册表加一条 manifest"，schema 进一步把"加一条 manifest"落为"加一组声明 record 后重新生成"，位区按 `namespace` 自然隔离、永不撞车（§5.4）。
- **易维护**：**单一真相源 + codegen 杀整类漂移 bug**；schema 可 diff、可版本化、可复现；CI 校验"生成物与 schema 同步"（stale codegen 直接标红），且 `KHR` 区自动对 OpenPBR 参考枚举（§4.5 约束1）。

#### 17.5.7 风险 → 解决方案总表

| 风险 | 解决方案 |
|---|---|
| codegen 增编译/构建成本 | 按 schema 内容哈希做**增量生成 + 缓存**；生成物入库，CI 只校验"新鲜度"（与 schema 同步），非每次全量重生 |
| schema 表达力不够（某瓣需复杂逻辑） | 明确划界（§17.5.5）：schema 管布局/契约，行为留在类型化 hook；schema 不追求图灵完备 |
| 版本迁移 / ABI 演进 | schema 版本与 **ABI v6** 耦合（§8），迁移 = schema diff；`registry_slot` 永不回收保证老位绑定稳定（§5.4） |
| 生成代码难调试 | 生成物**可读 + 源映射回 schema 行 + 确定性**（同源同输出）；调试视图亦同源生成（§4.6） |
| schema 自身偏离 OpenPBR 规范 | `namespace==KHR` 区由 ⑤/⑥ 自动对 OpenPBR 参考**枚举对拍**，偏离即 CI 标红（§4.5 约束1） |

#### 17.5.8 落地阶段（细化 §13 P1-g / P2-i）

- **S1（随 P1-g）**：定义 schema IDL + 注册表格式；把现有九类 kind 的既有字段**声明化**（先不生成），与手写布局做**平价校验**（schema 推导布局 == 手写布局，字节比对）。（✅ **已落地**：`pkg/prism_material_schema` 的 `schema/surface.toml` + `surface_schema()`；平价门禁 `prism_render_material/tests/schema_parity.rs`，对 2^7 全瓣遮罩字节比对。）
- **S2（P1-g 完成）**：codegen 产出 ① Rust 布局常量/瓣表 + ② WESL 解包；CI 以字节平价对现有手写布局守门，确认 codegen 无回归后切换为生成物。（✅ **已落地**：`prism_material_schema::codegen`（`emit_wesl_unpack`/`emit_rust_layout` 纯函数）+ `prism-material-codegen` 二进制（`write`/`check`）；生成物 `prism_render_scene/.../material_unpack.wesl` 与 `prism_render_material/src/surface_layout.rs` 已切换为生成，`surface.rs` 改为 re-export 生成常量；新鲜度门禁 `tests/codegen_freshness.rs` 守 committed==regenerated，`check` 子命令供 CI 调用。瓣表与 `LobeMask` 由 `surface.rs::layout_matches_generated_table` 对拍。生成 WESL 与手写行为一致，仅修正过期注释 36/`12+6*4`→40/`12+7*4`。）
- **S3（P2-i）**：扩展 codegen 到 ③ 金标准 / ② 分类·采样 / ④ 调试视图 / ⑤ 文档·合规枚举；**删除手写布局**，schema 成为唯一源；§11 双线对拍转为构造性保证 + 冗余回归。
- **S4（P2-i 收尾）**：schema 驱动 §4.5 三约束谓词 + §5 PCM 全 kind 注册；至此"加扩展点 = 加 schema record + 重新生成"全链路成立，`extensions_used/required_mask`（§5.4）由 schema 生成。

> 优先级：**高（工程杠杆，先行基建）**。§5.1/§5.4/§8.5 多处已把它当主干依赖——它是补瓣、合规门禁、双线对拍、PCM 全 kind 扩展共同的地基，应与 P1-h PCM 地基并行先行。诚实代价：需先把六处手写布局的隐契约完整反向声明为 schema（S1 平价校验量不小），且需长期维护 codegen 工具链本身。

### 17.6 glint / 测量 BRDF·BTF 瓣 + MaterialX 往返

- **glint / 闪光瓣**：车漆金属片、雪、沙的离散闪烁，现 GGX 微表面模型无法表达。作为开放词汇表新瓣（解析 glint，如 Zirr/Jakob 多尺度法线分布），走 §4.4 加法路径。
- **测量 BRDF / BTF 瓣**：对无法解析建模的真实材质（织物、复杂涂层），引入**测量数据瓣**（表格化 BRDF/BTF），作为开放瓣的"数据驱动但非 AI"成员——纯查表插值，确定性、可对拍。
**已落地（测量瓣全链，见 §13.a）**：测量 BRDF/BTF 不再是"只有 CPU 核"：
- **ABI（4 word，`PRISM` 槽 18）**：`measured_weight`（`independent`：测量数据自带能量，它*加*一份表驱动响应，而不是像 glint 那样重塑解析高光预算）、`measured_phi_d`（表的差方位分辨率——纹理尺寸表达不了的那一维）、`measured_scale`（把数据的自身归一化换算进渲染单位），加一个 pad。`requires_caps` 为空：取表只是一次普通纹理读，平台能力属于 **provider**。
- **provider = 材质纹理行**：表以普通材质纹理绑定（语义 `MEASURED_BRDF_SEMANTIC = 9`），着色器**扫描材质自己的纹理行**找到它（与 face-SDF 同一套路），所以 ABI 里不放槽位索引——那会在 bindless 堆重排时变陈旧。图集布局是契约的一部分：**宽 = `theta_h` 分辨率，高 = `theta_d` × `phi_d`**，纹素 `(i, j*phi_d + k)` 就是网格单元 `(i, j, k)`。
- **双线响应**：`measured_lobe.wesl`（GPU）从材质堆里用**整数 `textureLoad`**取 8 个包围纹素（绝不让硬件替我们预滤波一张 BRDF 表），再走 `measured_brdf.wesl` 已有的 Rusinkiewicz → 网格 → 三线性核；CPU 侧 `prism_render_shading::measured_lobe` 用同一套核与同一个"表 × `n·l` × 辐照度 × 权重 × scale"形状。逐光源在**principled 积分器**里相加（CPU `shade_principled` / GPU `shade_principled` 一一对应），权重 0、未绑定表、地平线下的光、零辐照度都精确返回 0，所以没作者过的材质逐位不变。

- **MaterialX 往返（round-trip）**：作者层（§4）不止"导入"MaterialX，还支持**导出**——结合 §4.5 向下投影，Prism über ↔ MaterialX 可往返（扩展瓣标注为私有节点），打通外部 DCC 协作。

**已落地（glint 全链，见 §13.a）**：上条"解析 glint"不再是数学核，而是**一等 ABI 瓣 + 真实着色路径**：

- **ABI（4 word，`PRISM` 槽 17）**：`glint_weight`（`coupled`：重塑高光、不加能量）、`glint_roughness`（小片取向散布）、`glint_density`（小片数/单位²，乘像素足印面积得期望小片数 `N`）、`glint_bin_half_width`（半向量接受锥半角，弧度）。四个字都由 schema 声明、codegen 生成布局，`prism_unpack_surface` 低位优先自动聚集。
- **估计量泛化到任意密度**：计数模型其实不关心采样的是**哪一个** `D`——期望对齐小片数就是 `N·D(h)·dω`。所以新增 `glint_ndf_from_density` / `glint_ndf_blended_from_density`，把"光滑密度"当参数传入，über 高光**各向异性**时也保持无偏，而不是偷偷把各向异性瓣换成各向同性 NDF。
- **shade-time 契约（两个估计量发明不出来的量）**：`glint_cell`（种子量化的表面单元，取 `geometry.uv`）与 `glint_footprint_area = |det dUV/dpixel|`（**由 P1-a 的解析 UV 雅可比直接给出**）。二者合起来决定种子：`cells_per_unit = √density`（一片一格）、`slope_bins_per_unit = 1/α_flake`（方向去相关尺度，即"多细的片在视角轻动时就开始闪"）、`level = 0`（单尺度；更粗足印已由 `N = density·面积` 表达）。**足印未知（=0）时保持光滑瓣**而不是当成"零片"（后者会把高光变黑），所以权重 0 与足印未知都是逐位恒等，老金标准不动。
- **精度（真机门禁逼出来的）**：`glint_bin_solid_angle` 改用半角恒等式 `1−cos(hw) = 2sin²(hw/2)`。glint 的接受锥只有几毫弧度，字面形式在 `1−cos` 上做相近数相减、丢掉 3–4 位有效数字（`hw = 0.01` 时 `cos` 的最后一个 ULP 就是 ~1e-3 的*相对*误差）；恒等式把 CPU/GPU 全链一致性从 ~1e-4 提到 ~1e-7。
- **门禁**：CPU `SurfaceSample` 侧 4 条集成门禁（足印恒等 / 确定性 + 空间·方向去相关 / **§10 能量契约**：512 个 cell 的集合均值 20% 内等于光滑瓣、且过半单次求值与光滑值不同——证明估计量真的在跑而不是被旁路 / 小片粗糙度确实是去相关旋钮）；真机对拍 `prism_render_material_gpu/tests/glint_gpu_parity.rs` 从**出货 WESL 抽源码**（含 `brdf.wesl` 的真实 `SurfaceSample` 结构）编译成 compute kernel，种子要求**逐位相等**、两条估计量入口 ≤1e-5。

> 优先级：glint **中**（视觉收益明确）；测量瓣 **中低**（场景特定）；MaterialX 往返 **中**（协作价值，依赖 §4.5 投影）。

**演进优先级小结**：**17.5 自描述 schema** 已深化为 PCM 单一声明源与全链路 codegen；**17.2 原理化分层**及 **17.1 运行时动态通道**均已有实现切片，不再是待启动项。当前着色系统的主阻塞是 Native 默认 composite 的真实主帧 GPU/CPU golden parity 与完整组合验收；P2-h 剩余的 reference parity 与其他扩展按各自图像/性能门禁推进。17.6 glint、17.3 光谱 RT、17.4 随机采样仍是后续演进方向。

### 17.7 Substrate 式光学组合：在现有材质管线内升级

> **交付状态：核心分层已有实现与默认主帧切片，L0–L3 整体尚未交付（2026-12-03）**。后续 §17.7.8 起的增量记录已落地的 IR、静态程序、运行时逐层参数/纹理、Native/GI 与默认主帧能力；早期缺口以相应后续增量为准。双层涂层是首个验收资产。本次必交付能力是：**不可等价归约的光学拓扑经同一条生产链编译、执行、计费、回退和验证**。保留 OpenPBR Surface 与现有快路径，不复制 UE 的像素存储格式，不引入第二套材质管线。

#### 17.7.1 语义：参数、闭包、覆盖和响应是四件事

| 运算 | 契约 | 不应误用为 |
|---|---|---|
| `ParameterBlend(A,B,w)` | 插值同一 schema 的字段；保留 §6 的 `LayerStack` 烘焙和逐瓣归一契约 | BSDF 混合、界面透射 |
| `Mix(A,B,w)` | 同一点微观面积份额，闭包响应为 `(1−w)·f_A+w·f_B`；采样选择分支后回报完整混合 PDF，端点精确回到原闭包 | 混粗糙度/法线，或直接插值 `ResponseOutput` |
| `Layer(top,bottom)` | 有序界面和介质：顶层反射、透入后基底散射，再透出并衰减；交换层序一般不等价 | 无序相加、把上层 alpha 当物理透射 |
| `Coverage(mask)` | 几何覆盖；由 cutout、阴影、深度和光线命中共享判定。未覆盖不贡献该表面，不产生内部折射 | `Mix` 的权重或玻璃透射 |
| `ShadingPlan::MaskBlend` | 既有着色模式的响应合成，可隔离通道（如 Lit/NPR `DirectOnly`） | 通用光学图算子；NPR、Unlit 和未声明物理传输契约的 Custom 不得混作可传输界面 |

- 类型端口区分 `Scalar/Color/Normal/Coverage/SurfaceClosure/Interface/Medium`；节点声明输入单位、颜色空间、槽位和适用域。界面含两侧 IOR 和局部着色帧；介质吸收系数使用场景长度倒数，厚度使用场景长度；薄膜参数继续用 schema 明示的 nm。反射/透射、表面发光和覆盖独立记账。已知物理界面参数不得靠静默 clamp 修正；运行时允许的动态输入范围由 schema 约束并经过校验。
- 首批原语：现有 OpenPBR 终端、介电界面、纯吸收介质、`Mix`/`Layer`；验证基准需要两个独立涂层和一个不透明基底。表面内部有透射不代表整个对象进入透明队列；队列按整体能否透射及几何覆盖决定。厚玻璃的介质进出栈、重叠折射、体散射以及相干薄膜相互作用是独立扩展，不宣称首版覆盖。

#### 17.7.2 编译和生产接线：沿既有接口演进

```text
MaterialX / OpenPBR / Prism authoring → MaterialArtifact → MaterialGraph
  → 类型检查、可达节点和依赖分析 → 类型化光学 IR
  → 等价单块：现有 SurfaceParameterBlock + 现有程序
  → 不可归约：静态专用程序 + 表面参数/资源绑定布局 + 成本与能力清单
  → 同一 MaterialRecord / MaterialExecutionTables / ShaderPackage
  → 同代 FrameSnapshot → Native / GI 求值 → 现有响应与合成契约
```

1. **作者层**沿用[资产编译入口](<../pkg/prism_render_material_authoring/src/artifact.rs#L471>)与[现有 IR](<../pkg/prism_render_material/src/ir.rs#L76>)；先类型化输入、拓扑排序、折叠常量、消除死节点、去重等价子图。`Layer` 的顺序参与哈希，稳定节点 ID 仅用于源定位，不能影响等价图的产物。资源引用用全限定语义及稳定身份；模板实例只可覆盖声明类型的参数槽。动态权重不能未经证明就烘焙进常量拓扑或交换 `Layer` 顺序。
2. **等价归约是证明规则，不是误差阈值**：恒等/零贡献消除、`Mix` 的固定端点、完全匹配 OpenPBR 内置 coat 的受限图可回到单块；匹配必须包含法线、纹理/动态槽位及边界条件。不能证明就保留拓扑。归约产生稳定诊断，旧资产不迁移、不增加资源读取；覆盖和材质类别保持不变。
3. **复杂程序接入[执行表](<../pkg/prism_render_material/src/execution.rs#L159>)**：`ShadingPlan` 仍选择程序及合成域；光学运算发生在响应生成前，返回既有响应通道，不额外铺满屏的闭包数据。首版拟在执行 program 元数据旁增加版本化布局描述，复杂记录引用有界参数切片（offset/count/schema），复用参数/纹理快照和 VT；禁止把拓扑塞进 `lobe_mask` 或预留位。实现前以绑定上限/WGSL 验证决定复用参数 heap 还是引入**仅复杂程序绑定**的旁表；任何可见 ABI 变化必须走 schema/codegen、版本和迁移门禁。首版不要求全屏附件或重做 G-buffer。
4. **资源生命周期**：在既有 [MaterialFrameSnapshotBundle](<../pkg/prism_render_app/src/material/buffers.rs#L539>) 中把程序、参数布局、纹理/VT、材质 generation/revision 和 GPU 分配的 owner 作为一致发布单元。旧帧持有旧资源直到 fence；新 revision 完成验证且上传成功后在帧边界发布。Native 复用 `SurfaceData`（UV/梯度、几何帧、着色帧和动态值），GI 由命中重建几何量并使用 ray footprint；缺失输入只可走明确声明的近似或拒绝，不能静默丢掉涂层。深度/阴影只消费必要的覆盖契约，不跑完整光学程序。
5. **所有权**：`prism_render_material` 管 IR、准入和执行契约；authoring 管导入、源位置和编辑诊断；shading 管共享求值；architecture 的 `reference_pt` 提供独立参考；render_app 管生产装配与读回。PCM 可扩展闭包词汇，但须声明能量策略、输入/能力和成本；没有验证样本不得晋升为 shipped 原语。

#### 17.7.3 画质：参考积分、快速近似与跨视图约束

- **独立参考**：路径追踪逐界面采样反射/透射、介质段吸收及多次内反射；维护方向、两侧 IOR、吞吐及 PDF，验证 `eval/sample/pdf` 一致性和折射的 transport mode。它独立实现组合与积分，不直接复用实时近似。现有 §17.2 单块参考不是任意层栈参考；新增覆盖真实纹理、独立法线和透射之后才能比较整图。
- **实时**：从已有 coat/base Fresnel 两程项出发。可用有界单次/分阶多次散射近似，但粗糙界面下不能把标量透过率相乘宣称是精确解；对掠射、全反射、互反性、法线偏转导致的背面能量泄漏和多层变暗/变亮做专门检查。纯被动材料做单侧/双侧白炉试验，考虑透射与吸收；发光不算被动散射。各闭包的镜面峰位置、能量与透射色分开验收，避免均值掩盖相消错误。
- **时空一致性**：每层独立采样并按自己的法线方差做 specular AA；屏幕空间用可靠 UV footprint，GI 用射线足印或标记过的近似。遮罩 mip 要保覆盖并避免跨岛串色。glint 种子锚定表面，不使用未经重投影的屏幕像素坐标。响应或覆盖发生非连续变化时，用现有 history/reactive 机制对受影响对象失效；VT 填充和运行档切换需单独检查闪烁、鬼影与粗 mip 色漂，不能靠吨映射压掉回归。
- **效果顺序**：主基准为透明保护层／有色粗糙涂层／氧化金属，交换前两层应改变参考响应；下一批验证湿膜/多孔底材、车漆 glint 和纤维/绒层；薄壁与厚玻璃分开验收。可移植主线使用 RGB；离线光谱参考只对有色吸收、薄膜等场景作附加基准，不作为移动/Web 默认执行要求。

#### 17.7.4 性能与资源：先有上界，再拿真机证据

- **工作上界**：编译按目标 profile 输出最大活动闭包、展开指令、纹理/VT 查询数、采样/界面步数、临时值与持久/瞬时字节上界；在展开和内联前检查预算。该估算用于准入，不是毫秒承诺。`Cost(frame)` 至少分解为分类/提交、可见像素 × 查询和闭包成本、GI 命中、上传与 PSO 冷启动；真机报告波前分歧、带宽、寄存器/溢出和缓存命中（硬件不支持即标注）。
- **运行分派**：先复用现有 pass 和分类；普通材质不走新增分支或资源读取。复杂覆盖集中且测量有收益时，按程序族/布局合批，合并小 bin，批量间接 dispatch；没有复杂材质不得调度额外 pass。不要按每个实例生成 PSO；当分桶、scatter 和额外 dispatch 超过收益，保留经过验证的同语义链接分派。首版不引入全屏闭包缓冲、逐像素解释器或不定长 GPU 循环。
- **缓存/置换**：shader package key 含有序规范拓扑、静态开关、编译器/ABI/能力与资源布局版本；实例常量、动态湿度、纹理驻留不会生成新 PSO。参数烘焙/DDC 另键入资产内容、色彩空间和 mip 规则，运行时句柄不入持久键。使用既有 asset build 与 PSO worker：热门变体预热、同 key 请求合并、按优先级分摊提交和编译；队列/缓存有硬额度。缺失 PSO 不在 draw 时同步编译，先用同语义已验证产物或保留上一有效版本。光照缓存不能把未经方向重映射的界面传输跨方向复用；失效包含相关材质和 VT 内容 revision。
- **目标分档**：Portable/主流/高端以设备能力和测量确定，不把后端名字等同于档位；Portable 首先验证 non-bindless/atlas，GI 可减少采样或用经认证的方向近似。按材质/平台/传递选择已编译方案：先降输入细节和采样，再用保层序的经验证近似；仍超额时仅允许作者批准的独立替代资产，或拒绝该目标。不能在像素间按本帧预算砍层，不能静默把光学 `Layer` 变为参数 lerp。
- **启动预算（提案，不是实测）**：锁定首发目标适配器、驱动、分辨率与场景后签署预算。建议主流 1440p/60 fps、20% 复杂屏占、热态下，Native 光学增量 p95 ≤0.8 ms/p99 ≤1.2 ms，GI 光学增量 p95 ≤0.4 ms；额外峰值 GPU 驻留 ≤32 MiB（含过渡双版本与瞬时分桶，另列剩余纹理/VT预算）。旧材质场景无新增 pass/全屏附件、GPU 帧 p95 回归同时 ≤2% 和 ≤0.10 ms；先测 A/A 噪声，噪声大于阈值时结论为不充分。不同档位不得直接沿用这些数值。另测 0/1/20/50/100% 覆盖、多实例多材质、VT miss/设备恢复、冷/热 PSO 因素；100% 覆盖是压力场景，有明示尾延迟和存储上限，不套用 20% 目标。扩展[现有性能证据入口](<../pkg/prism_render_app/tests/material_performance_evidence.rs#L701>)输出 p50/p95/p99、实际 GPU 时间戳/不可用标记、冷启动/热编排队和字节分项，不能用 CPU wall time 代认 GPU 通过。

#### 17.7.5 安全与健壮性：不信任资产、产物和运行时索引

| 边界 | 强制措施 | 失败行为 |
|---|---|---|
| 外部 MaterialX、贴图、资产包 | 不解析外部实体/联网依赖；依赖限定资产根与清单；解码前检查大小、维度、乘积溢出与膨胀上限；图、引用、嵌套深度和累计资源计额，迭代式环检测，自定义节点只可引用允许目录 | 导入错误含源节点和额度，不触碰当前有效版本 |
| 编译、缓存和 package | 编译 worker 有时间、内存、产物大小、并发与排队上限；线下使用允许原语和经审计的可信模块，不执行资产文本提供的任意 WESL。缓存命中仍验证版本、摘要、能力、布局和资源清单；摘要只保完整性，不代表可信来源 | 报告阶段/原因；取消过时请求；验证完整后才发布，不反复重试坏产物 |
| GPU 绑定和热发布 | CPU 与 WESL 检查句柄 generation/revision、程序族、切片对齐与范围、纹理/VT 归属；用 checked arithmetic 验证 offset/count，不能依赖 robust access 把错误吞成零；写 `ResponseOutput`/history 前验证有限性与通道约定。限制每帧任务数及分派/分配规模 | 无效提交不进入执行队列；帧内检测失败时清除该响应并标记无效，不写入历史；合法但不支持的能力才走批准替代 |
| 失效与恢复 | 上一有效快照只在其设备与资源代仍有效时复用；device loss 后重建缓存/资源，由唯一帧发布点切换，新旧版本不得拼接 | 编辑器带诊断保留上次有效画面或使用内置诊断材质；运行时使用内置有效诊断路径，无 CPU panic 或无界等待 |

安全验收覆盖 parser/IR/读取器的有界 fuzz/property 测试、截断/未知版本/NaN/超额输入、资源耗尽、并发热更/取消、过期缓存与 owner、GPU 故意失配的防御性 readback。`unsafe` 不因材质表达引入；必要低层操作留在既有 driver 边界、按仓库规则证明前置条件。测试错误诊断限频，不能让失败日志成为额外帧开销。

#### 17.7.6 作者体验、迁移和诊断

- 同一材质资产内提供图与层列表两种视图、模板/实例覆盖、节点和层稳定 ID、遮罩/法线/反射/透射/能量 debug views；层重排影响光学结果，界面应直接展示。发布前预览使用与目标运行相同编译产物；参考模式独立且明确标识。
- 每个目标输出可复现的编译报告：快路径/专用程序、成本上界、缺少的能力、近似规则/误差和受影响节点、素材回退身份，以及同场景的 GPU 成本。MaterialX 标准子集 round-trip；无法保留拓扑时以有版本的 Prism 扩展保存或显式报告有损导出，不把导出近似写回源图。
- **发布前重构策略（按当前用户要求）**：不保留旧 runtime API、旧 ABI reader 或双轨执行。作者资产使用当前 schema 和编译器重建；保留 OpenPBR 的参数语义与快路径，不要求兼容过期二进制产物。ABI 演进必须同步 producer、consumer、shader、缓存版本及门禁，旧缓存明确失效。帧内更新、回滚和资源回收仍使用当前协议内的同代合法快照，不用旧 API 兼容层替代资源所有权。项目/目标级阶段开关只控制准入，不改变 L0–L3 交付范围。

#### 17.7.7 交付、门禁与取舍

**完成定义**：L0–L3 是本次重构的必交付阶段，原有单块路径的生产验收和光学组合验收都必须通过。双层涂层样例跑通只代表 L1；没有 GI、作者工具、安全、跨后端和性能证据，不能结项。L4 保留为后续高端扩展；上线前可用功能开关分阶段验证，但开关不改变交付范围。

| 阶段 | 产物及退出条件 | 不能据此宣称 |
|---|---|---|
| L0 语义与基线 | 类型化 IR/预算准入；测试无环、有序哈希、合并规则；单块 OpenPBR 的兼容基线与独立参考，复测 Native 默认管线和性能 A/A | 任意层栈已接入 GPU |
| L1 首个主帧 | 一张可归约图走旧程序且 ABI/覆盖保持；一张两个独立涂层＋不透明基底的图走静态程序。真实主世界发布到默认 Native，读取 HDR、identity、响应及资源 revision；关闭顶层、互换层序、吸收扫值与独立法线均对参考 | 玻璃/GI parity、生产达标 |
| L2 传递一致性 | Native/GI 使用同一拓扑/语义，覆盖二跳着色、VT/动态参数、阴影覆盖、历史与切换；不同预算的误差可追溯；真机回读覆盖失配、设备恢复与帧飞行更新 | 所有适配器或所有原语一致 |
| L3 生产准入 | 资产工具、预算报告、替代策略和安全门禁可用；至少 Metal 与第二种目标后端实机，覆盖 bindless 和 Portable（若首发含该档）；归档性能/画质证据后才能默认开 | 超过 UE Substrate |
| L4 高端扩展 | 分层玻璃、闪片、纤维、光谱等各自过传输/时序/预算门禁；做锁版本的外部对标 | 单凭特效数量判定领先 |

**画质签发口径**：固定几何、光源、曝光、随机种子策略、镜头和 footprint，独立路径追踪按收敛区间生成无偏向的参考。输出线性 HDR 相对误差（含低亮度分母下限）、色差、掠射角 ROI、峰值/峰位、白炉能量、遮罩边界以及运动补偿后的时间误差 p95/p99。不同求值目标分别签样；初始 L1 建议白炉超能量 ≤2%、受控静态 ROI 归一化 HDR RMSE ≤5%、掠射 ROI ≤10%，阈值需按收敛噪声和色彩基线确认，不能用这些阈值替代逐边界性质测试。UE 对标额外锁 UE 版本、等效着色语义、设备、分辨率、AA/升频与光照特性；同时公布不等价项、GPU 尾延迟、显存、编译/首次显示成本。接近成本时误差更低，或接近画质时成本更低，才支持有限场景的领先主张。

**八维评估（按仓库设计规范，均为设计状态）**：性能部分（快路径与静态上界明确，待全帧证据）；效果部分（已有单块参考，层栈与图像待验）；易用性部分（模板可复用，层编辑与诊断待接线）；维护性部分（单源 schema 和职责明确，禁止各 pass 复制公式）；扩展性部分（类型端口/PCM 开放，复杂 ABI 待评审）；迭代性部分（版本化产物及 L0–L4，迁移待实现）；健壮性部分（事务发布与明确失败分流，恢复矩阵待验）；安全部分（不可信图/资源有分层边界，额度和测试待落地）。关键取舍：牺牲一部分任意实时可编程性换取可验证成本、跨平台一致性与安全；用静态专用程序换波前效率，同时对 PSO 膨胀设门禁。默认采用最小增量，证据不足时保持 opt-in。

#### 17.7.8 方向性闭包与开发边界（2026-12-02）

**开发目标仍是 L0–L3 完整交付。** 验收可以滞后于开发，但不能把既有 RGB transport multiplier、
CPU 数学测试或一个 Unlit Layer 样例当作独立多层 BSDF 的生产完成。AAA 画质要求以具体误差、
稳定性和成本证明，不能由产品定位替代。既有 `optical_codegen` 继续代表受限 transport 模型；
方向性闭包路径必须在 Native/GI 都完成切换后，才可以关闭这个开发缺口。

`prism_render_shading::layered` 已增加可执行的方向性 CPU 核心：

- 编译已准入的 `OpticalProgram` 到致密依赖顺序。终端保留独立的完整 `SurfaceSample`、法线、
  切线和 beam transmittance；重用既有 OpenPBR 直接光内核，各向异性、coat、sheen、SSS 等
  不复制第二套公式。`ParameterBlend` 由 provider 在参数域求值，缺少对应 evaluator 时拒绝。
- texture/normal-map 由不可变 snapshot provider 按每层语义解析。共同上下文包含真实 UV、
  几何法线、位置与可选 footprint；未知导数不是零导数。CPU registered-response resolve 已传入
  重建 geometry 与调用方 footprint area，不用固定 UV 构造“已采样”的表面。
- 每个入射方向先求各终端，再执行有序 `Layer`/`Mix`/`Coverage`，最后按光源积分。`Layer`
  分别计算入射和出射 Fresnel 与 Snell 路径长度，Beer 吸收使用两段实际长度；入/出 beam
  分开传递，不能把嵌套层的出射衰减当成入射衰减。全反射关闭被遮挡的传输，几何背面抑制
  法线偏转造成的反射漏光。`Mix` 混闭包响应，不 lerp 法线；几何 coverage 单独返回。
- 发光在独立 source 求值中计算一次，下层光源穿过上层介质时只衰减出射段；增加解析光数量不会
  重复添加 emission。直接光接口返回线性、未预乘响应，不把 coverage 当透射或吸收。
- `LayeredWorkspace` 在 worker 建立时分配，后续 prepare/逐光求值复用；节点查找和边解析在
  编译时完成，每层 view-only `PrincipledPre` 在采样准备阶段计算。workspace 以共享编译布局
  身份做常数时间匹配；坏 prepare 先撤销可执行状态，不复用上一着色点。积分显式限制样本数。

**该 CPU 模型是明确的单次传输近似。** 它还不重映射下层 BSDF 的折射方向、不积分粗糙界面的
角分布卷积，也不计算层间全部多次散射；不能据此宣称层栈白炉已守恒。独立 reference 保持独立，
后续方向重映射/粗糙层/多次散射模型必须有版本化近似规则及误差证据。beam 系数是排除显式
Layer 界面的终端传输，不能把同一界面再编码一次。面积混合后不存在唯一着色法线，非端点
`Mix` 的后续界面使用共同几何边界，两个端点仍保留原闭包边界。

**双侧界面基准修正（2026-12-02）**：层间 `eta_b / eta_a` 可以小于 1，不能复用会将
OpenPBR 表面 IOR 抬高到至少 1 的 helper。CPU 现在直接按该界面的 Snell 结果计算两偏振
Fresnel，与 GPU 的双侧界面语义一致；法向解析式、倒数比值、全反射和 Beer 路径长度有
独立解析测试。该修正保持现有单次传输近似，不代表折射方向重映射或多次散射已实现。

CPU 的 `AnalyticLayeredCpuResponse` 可进入既有 `CpuResponseRegistry`，当前处理 directional/
punctual 光。面积光、IBL、ambient 的完整积分需要 lighting owner 提供方向与估计器权重；该
窄 adapter 对这些未处理输入显式拒绝。通用 `integrate_direct_samples` 可接有界已加权方向样本，
不把缺失环境项静默置零。Native/GI 的静态 shader lowering、完整生产发布及 GPU/reference
矩阵继续开放；GPU 不引入逐像素 optical-row interpreter 或新增全屏闭包缓冲。

作者编译现在可以通过 `MaterialArtifact::compile_runtime_response_with_report` 同时取得原始
编译结果和目标报告。报告区分结构确证、编译器估算和未知测量，输出有序拓扑/schema、能力、
预算决策、源节点和近似/替代资产诊断。终端节点数不是活动 BSDF 瓣数，IR instruction cost
不是机器指令数，静态字节数不是峰值 GPU 驻留；缺少这些证据时报告保留 Unknown/Unverified。

**运行时预算报告 v2（2026-12-02）**：bound directional 编译提供同入口的目标报告，新增
实际 optical span 的 word/byte 数、独立终端槽数量及层专属纹理行数。数值由已验证的布局和
资源分区取得，包含参数块 header，但不包含基础 surface、allocator 对齐和 COW 双版本。
目标必须声明 `RuntimeOpticalParameters` 能力；严格字节额度可在资产发布前拒绝超额产物。
无 optical span 的普通材质为确证零；只有 IR、缺少编译产物时保持未知，错误归属或纹理
分区直接拒绝，不能以零字节通过预算。报告仍保留原编译结果，由调用方执行准入决策。
该统计在作者冷路径执行，不新增 GPU binding 或逐像素成本；fetch、寄存器、驻留和毫秒数
仍需各自证据。它改善性能准入、作者诊断、维护与扩展，并保留画质/时序/恢复的独立门禁。
调用方必须检查 target admission，不能因返回了可编译 response 就绕过目标 profile 的拒绝。

#### 17.7.9 静态方向性 GPU 分层开发增量（2026-12-02）

`directional_codegen` 已把准入的光学拓扑展开为逐方向静态程序。每个终端保留独立 OpenPBR
参数与切线空间法线/切线，调用 Native 与 GI 共用的生产 OpenPBR primitive；view-only pre
在逐光循环外准备，图运算直线展开。入射 beam、出射 beam、两程介质吸收、发光和 coverage
独立传递；嵌套层保留顺序。源节点 ID 不影响 executable，f32 常量保持可往返精度，生成源码
另有 64 KiB 上限。当前 measured/glint 没有该路径的 table/footprint binding，明确拒绝。

`MaterialArtifact::compile_runtime_response_with_directional_resolver` 使用既有不可变 optical
执行表与 response link 进入 Native/GI。shader-local optical result 区分旧 transport payload
与完整方向性响应，没有新增 storage buffer 布局或全屏闭包附件。方向性响应先求值并跳过
不再使用的单块左右臂；当前与 response-level MaskBlend 同时出现时拒绝，避免悄悄覆盖合成。
光学描述表只供 identity admission，composite 按静态程序求值；实际读取的 execution plan
在 frame graph 中声明。新增 fabric 资源追加身份，不移动已有 lighting-map/params/identity ID。

工作树已有物理 Metal 证据：Native seeded GBuffer fixture 中的单涂层与双独立涂层＋金属
基底，包含独立法线、交换层序、吸收变化，response/HDR 与 CPU 单次传输模型对照；GI fixture
执行真实 BVH hit→evaluator→candidate，并读取两个独立法线样本。**这些不是默认主世界发布
到完整场景的 L1/L2 签发，也不是 realtime↔独立 path-traced reference parity。**

仍缺少的开发内容必须继续实现：终端目前冻结到静态 package，尚未接入每层动态参数切片、
纹理/normal map/VT 与实例资源布局，参数变化仍可能改变源码。Native 当前仅处理 directional/
punctual，area/IBL/ambient/GI 环境输入明确拒绝；GI evaluator 仍使用既有单位法向探针光照
上下文，没有场景真实光源的生产传递。下层 BSDF 折射方向重映射、粗糙角卷积和完整层间
多次散射、完整作者编辑、跨后端与性能/参考图像门禁仍开放。不能把这次硬件局部对照写成
Substrate 完成或 AAA 画质/预算达标。

#### 17.7.10 运行时层参数与 ABI9（2026-12-02）

方向性终端增加独立、版本化参数 span，复用既有参数 heap 和 COW allocation，不新增 GPU
storage binding。ABI9 在 header 尾部追加 offset/word-count，原 surface span 保持精确长度；
schema 生成 ABI 版本，九个 header mirror 有位置/类型一致性门禁。当前只支持 ABI9；项目
未发布，不保留 ABI8 读取窗口或旧字段别名。shader/package 必须按当前 ABI 重编译。

`DirectionalParameterLayout` 由图与固定字段布局生成，数值、实例身份、heap 地址不进入
executable。每层使用既有 packed OpenPBR schema，独立 normal/tangent/beam；上传时填入
surface offset/generation/revision owner proof。Native/GI 校验版本、layout hash、span 范围、
owner 和有限数值后读取。authoring bound resolver、实例 `layer:N:字段` 覆盖、registry 发布及
真实参数上传已接通；旧帧被持有时更新分离整组 allocation。层 schema 和批次/覆盖额度分开。

Metal 测试证明同 pipeline 数值更新、两个 GI hit 材质共用一程序且保持独立数据；错误 hash、
owner、跨度、地址、IOR 和薄壁布尔值清除响应。仍缺每层 texture/normal-map/VT 的归属与
绑定、动态界面/介质/权重输入。runtime ParameterBlend 当前明确拒绝，不能把已混合终端
当成独立参数继续更新；静态 resolver 入口保留。该增量不关闭完整 L0–L3。

#### 17.7.11 每层纹理归属、独立采样与当前版本（2026-12-02）

本节首次实现使用参数块 version 2，现行版本见 §17.7.12。基础表面的纹理前缀与各层依赖顺序区间形成完整分区，
每层最多 32 行、总计最多 128 行。区间由 CPU 构造，不允许交叠、遗漏或越过材质资源范围；
registry/definition 在发布前验证总数和层可消费语义。header.texture_count 仅暴露基础前缀，
texture allocation、资源快照与 lease 仍持有所有行，避免基础 fold 重复消费层贴图。
上传填入真实 texture heap 起点，shader 同时核对它及参数 span owner/generation/revision。

Native/GI 每层独立折叠 OpenPBR 参数与法线，复用已有 sampler/VT、sRGB、normal scale 和
离线法线方差语义；法线改变后重建正交切线帧，coat normal 保持自己的局部变换。共享
`material_folded_parameters` 避免两端复制字段映射。Native 使用显式 UV footprint 选择 LOD，
registered geometry 带 footprint/valid；GI 当前无 ray differential，明确使用 LOD0 近似。
层的显式贴图在资源失效时拒绝，不能自动变为白色或平法线；VT 地址只解析一次再采样。

authoring 提供事务式 `bind_layer_texture_partition`，实例使用唯一 `layer:N:texture:M` 字段，
没有同一槽位的平面别名。纹理/驻留和数值更新不生成 shader 新源码；资源布局与实际 lease
进入既有分组和不可变 publication。按未发布项目要求移除 ABI8 decoder，不保留旧参数块版本。

物理 Metal 已通过独立颜色/法线、法线方差、portable→VT 切换、GI hit→candidate、纹理
owner 失配及越界/交叠/未知语义/失效 generation 的局部门禁。完整资产主帧发布、阴影/cutout
共享覆盖、ray footprint、真实 GI 光照、动态界面/介质/权重、参数域混合、PT 参考、作者工具
与跨后端/性能预算仍需完成；不能将本轮通过扩展为完整 Substrate 或 AAA 签发。

#### 17.7.12 动态光学输入与 CPU/GPU 一致性（2026-12-02）

方向性参数块当前版本为 **3**，不保留旧参数块兼容入口。每个可达 scalar、coverage、
interface 和 medium 源分配四个 word，置于所有终端/纹理区间之后；共享源只有一个槽，
更新同时影响所有引用。实例目录按 `optical:节点ID:value/eta_a/eta_b/absorption/thickness`
声明字段，吸收量纲为 scene-unit 的倒数。一次事务先收集字段，再验证完整 IOR 对和吸收乘
厚度；非法值、错误类型、未知源和溢出不改变上一有效实例。

bound 源码与布局身份只包含有序拓扑、schema、ABI 和字段布局，默认数值与 terminal content
不进入 executable；同编译产物与资源布局的定义修改这些默认值时保持 program topology key。CPU owner admission
额外核对完整节点 ID 顺序，避免 canonical hash 相同但节点重编号时沿用错误的参数槽。
定义准入也核对 override 的真实 target，不能仅因字段名、metadata/default 相同而接受旧索引。
执行 catalog 仍按精确 authored optical program 注册；相同源码的跨定义执行入口共享已由
§17.7.13 接通。新代码/静态变体仍需编译，不能外推为任意整包变化都不重建。

CPU `prepare_with_inputs` 将参数快照复制到预分配 workspace，编译期解析源索引；prepare 和
逐光求值不新增分配，每光不查找图节点。Native/GI 静态程序在光循环外读取并验证输入、
padding 与物理范围，无新增 storage binding 或全屏附件。CPU 的介质边界修复为两侧 IOR
Fresnel，退出介质时保留小于 1 的比值，避免表面 OpenPBR helper 的 IOR 钳位造成错误。

严格物理 Metal 的方向性 Native/GI 测试 **9/9** 通过，包含同 pipeline 输入更新、独立 hit
材质及纹理、coverage 分账、坏输入/owner 清零与恢复；CPU 分层相关筛选 **20/20** 通过。
Native 测试仍是 seeded GBuffer consumer，GI 仍是单位探针光上下文，不能签发完整 L1/L2。
完整资产主帧分层、透明/阴影、真实 GI、ray footprint/LOD、runtime ParameterBlend、独立 PT
图像、作者工具、跨 backend/adapter 和预算门禁继续开放。

#### 17.7.13 独立资产身份与共享光学执行入口（2026-12-02）

`MaterialExecutionTables` 将精确作者身份与生成函数分开：每个 `OpticalProgram` 仍有独立
descriptor，CPU plan/binding 必须完整匹配该图；字节完全相同的源码共用一个 `Arc<str>`
和稳定 source-owner descriptor。BLAKE3 摘要只缩小冷路径候选，命中后仍逐字节比较，
不同源码、静态数值或布局不能因 hash 命中而合并。注册同一图的不同源码仍拒绝并保留旧值。

GPU plan 的 optical selector 指向已发布的 source owner，沿用现有 descriptor/node 表、
身份校验和静态 dispatcher。新增同源码资产只增加必要的资产/plan 数据，不再追加重复
函数或 switch case。先保留但未编译的低编号图，后补源码时复用已有 owner，不能抢占并
重命名活跃函数。旧表快照继续持有自己的身份和源码，参数/纹理 span 仍归各材质所有。

Native 与 GI 的 pipeline cache 当前都按完整 link source 比较；相同源码资产追加后该
key 逐字节不变。不同函数、registered body、编译器/设备能力改变仍按原路径重建，缓存
生命周期及 GPU completion 所有权保持原契约。本增量不新增 GPU binding、storage 表或
逐像素图解释，也不改变 OpenPBR/层间传输近似。

多维评估：性能以冷路径摘要查找、源码共享和避免重复编译改善；效果保持原函数和独立
输入；易用性不要求作者手工合并资产；维护性将去重收口 execution catalog；扩展性支持
现有静态与 bound body；迭代性以旧快照和稳定入口隔离增量；健壮性验证后补身份及冲突
失败保持；安全性以完整图匹配、字节比较和 GPU 既有 owner/span proof 防止错误别名。
真机已覆盖 Native/GI 共享函数、独立参数/纹理和非零 owner，仍缺完整资产主帧矩阵、冷/热
编译时延及 P50/P95/P99 预算，不能把源码不变写成毫秒预算通过。

#### 17.7.14 默认主帧中的 bound 资产与发布成本（2026-12-02）

`PrismRenderScene::publish_material_runtime_response` 将 authoring envelope、完整 record、
静态源码和精确执行计划作为同一发布事务；包络/record 图不一致、缺源码/绑定、异源 layout
和错误纹理分区在主世界拒绝，旧材质及执行表/epoch 保持不变，避免延迟到 extraction 才 panic。
合法静态 optical 没有 runtime 参数块时仍按静态契约准入。

执行表增加不可伪造的共享 publication receipt：clone 保留 receipt，实际修改 package、program、
plan、optical descriptor 或 source 时更换；精确重复注册不变。主世界参数更新复用同一
receipt 时只推进 material epoch，既有 execution GPU version 和链接源码保持，避免无谓的
整表重传。比较是常数时间 Arc 身份检查；独立重建的表仍保守重发，不能用 hash 相同替代
同一 publication。旧 receipt 被持有时不会因地址复用产生 ABA。

新增严格 Metal 用例以 MaterialX surface + typed optical graph 构造真实 `MaterialArtifact`，
调用 bound authoring 编译器，把两个独立涂层与金属基底发布到主世界。默认 `App::update`
经过 extraction、prepare、可见集合队列、Surface encode、identity 和 composite，逐像素
读回 HDR、16-word response、surface ID、真实 header 和 optical span，与 CPU 同模型 golden
比较。两种层序各测关顶层、独立法线、吸收扫值、退出介质 IOR、Mix 和 coverage，共 14 张
8×8 输出；每张独立几何覆盖为 16 像素，背景也校验清零。response 绝对门限 0.003、HDR
0.004 保持。仅为观察参数字节，在首帧前通过现有 constructor 添加 COPY_SRC；没有手写
GPU 材质行、替换 recorder、seed GBuffer 或绕过默认 graph。

同一表数值更新的实际提交 render/compute pipeline IDs 及 execution version 保持。
上一帧 completion 未确认时，COW 已上传新参数，旧图/快照字节不变；队列返回
`CompletionUnconfirmed` 且不提交下一帧。确认 completion 后恢复默认队列并验证新画面，
不放宽队列所有权约束。CPU 独立分配计数还测得 workspace 建好后五个分层求值接口在
128 轮动态/静态切换中零分配；这不是 GPU 时间或帧预算结论。

本轮非空默认主帧严格 Metal **7/7**、材质 all-targets **1076/0**、主世界准入 **13/0**、
Native extraction **12/0**、分配计数 **2/0**。关闭的是本例 bound 作者产物的默认主帧
发布与数值/COW 回归；完整多材质/逐层纹理矩阵、阴影/透明、真实 GI、ray footprint、
runtime ParameterBlend、独立 PT 整图、编辑器、跨后端和 P50/P95/P99 预算继续开放。

#### 17.7.15 逐层真实图片发布与驻留（2026-12-02）

`publish_material_runtime_response_with_textures` 原子发布 response、catalog 与有序图片引用，
逐行校验 count/semantic；普通发布和换代清除旧引用。render reconcile 事务式解析真实 slot、
generation 和 sampler，保留作者 metadata，并持有每次使用的 lease；重复图片和跨材质共享
均精确计数，容量失败保留旧状态并支持 quiet-frame 重试。

authored snapshot 独立于 VT residency 改写：同 revision 的相同作者输入可安全重抽取，作者
输入被改则拒绝。同引用、同作者 texture rows 的数值更新验证 live leases 后复用 runtime rows，
省去整 heap 克隆及图片重新 acquire/release。未捕获真实 source 时撤销 readiness，不以空 VT
或白图通过材质上传；正常帧检查借用 lease，避免新增临时图片 map。

真实 MaterialX image bindings 与主世界 `Assets<Image>` 已在默认主帧验证：三层六张独立图片，
颜色、普通法线、带方差法线的逐项更新，以及非法格式、图片移除、同身份修复、新身份替换。
两种层序共 26 张逐像素 golden，response/HDR 误差门限不变；更新保持实际 pipeline IDs、
execution epoch 及不变图片槽位，新图片身份替换则只使对应槽位换代。严格物理 Metal 主帧
**8/8**，app material 筛选 **190/0**，Native 准入/extraction **13/0 + 12/0**，见核验文档 §8.35。

这是 1×1 图片与 semantic 0/3/11 的生产切片；完整尺寸/mip/过滤/semantic 与多材质矩阵、
透明/阴影、真实 GI、runtime ParameterBlend、完整层间传输、独立 PT 整图、作者工具、跨后端
和性能预算继续开放。槽位稳定与避免 heap 克隆不转换成 GPU 毫秒或 P50/P95/P99 预算通过。

#### 17.7.16 runtime OpenPBR 参数混合（2026-12-02）

bound directional 编译现在支持 `ParameterBlend` 的运行时参数域求值。resolver 必须对相应
schema 显式声明 `DirectionalParameterBlendSchema::OpenPbrSurface`；未声明或自定义的
插值规律仍拒绝，不把任意 schema 误认为 OpenPBR。该更新取代前述历史增量中对 runtime
ParameterBlend 的拒绝状态；静态 resolver 仍服务不可变参数包，不参与 bound blend 求值。

布局只为真实 surface 叶子分配可编辑槽，混合结果没有可独立编辑的冻结副本。拓扑有序展开，
权重来自同一 version 3 optical span；嵌套混合在独立纹理/法线采样后、BSDF 准备前执行。
53 个 schema 字段由单源字段表生成插值，发光颜色与强度分别插值后才计算发光；coverage
使用混合后 opacity 与 base alpha 的乘积，不能混合已完成的 lighting response。法线/切线在
共同空间归一，normal variance、coat frame 和 beam 一起传递。内部混合要求 thin-wall 离散
状态相同，精确端点保留所选 surface；退化帧、坏权重或未知规律显式失败。

CPU provider 取得本次 `prepare_with_inputs` 的实际输入快照，静态 `prepare` 则恢复作者默认。
编译期区分参数依赖与光照依赖，只有真正被光照消费的终端才分配准备槽/展开逐光求值；
参数叶子不额外准备独立 BSDF。无新增 storage binding、全屏附件或像素图解释器；现有 ABI9
与参数块 version 3 保持，之前不支持的拓扑得到自己的布局/源码身份。shader-local
`RegisteredLayerSample` 新增完整 sampled parameter payload，Native/GI mirror 有结构门禁。

Metal 已验证 Native/GI 动态叶子、权重、独立纹理/normal、嵌套混合和离散端点；默认主帧
新用例由 MaterialArtifact 发布，覆盖两种参数输入顺序、14 张逐像素输出、同 pipeline 数值
更新及旧帧 COW/完成证明，未 seed GBuffer。主帧 **9/9**，方向性 GPU **13/13**，额外的
CPU 嵌套混合分配计数纳入 **3/3** 门禁。证据与失败修复记录见核验文档 §8.36。

八维取舍：性能通过消除参数叶子的独立光照工作和复用静态源码改善，CPU 嵌套 prepare/
求值的零分配已有计数，GPU 毫秒预算未签发；效果保证参数先混合及独立采样，仍保留现有
单次层间传输近似；易用性沿用层字段与实例事务；维护性由单源字段表生成；扩展性通过显式
schema policy 防止误解自定义规律；迭代性保持参数和程序身份分离，未保留旧 provider 签名；
健壮性验证热更新、坏输入和静态恢复；安全性复用 owner/span/纹理分区检查且不新增 unsafe。

继续开放：真实场景 GI 光源、ray footprint/LOD、共享 shadow/cutout/透明 coverage、完整
折射方向重映射/粗糙角卷积/多次传输、独立 layered PT 整图、完整图片与材质矩阵、作者工具、
第二后端和 P50/P95/P99 生产预算。参数混合闭环不代表完整 Substrate 或 AAA 生产交付。

#### 17.7.17 GI 命中几何上下文与 evaluator ABI2（2026-12-02）

GI 的 registered/optical adapter 不再把 world position 固定为零，也不再用采样后的着色法线
替代几何边界。trace producer 由真实三角形边叉积生成 world winding normal，同时记录
`origin + direction * t`；插值平滑法线、每层法线和普通 normal map 保持独立。evaluator
分别构造几何与着色帧，将真实位置/几何帧传给两条响应入口；`RegisteredView.position`
是当前射线的起点，通过原始未归一化方向和 t 重建，非单位射线保持原参数化。

Native hit 记录从 32 增至 **36 words / 144 bytes**，新增的六个 float 使用原末尾两个空槽
和四个新 word。Native evaluator ABI 升为 **2**，不保留 ABI1 或 128-byte hit 的兼容读取；
材质 header ABI9 与 optical span version 3 不变。host、trace shader、evaluator 和 candidate
使用同一现行 stride。布局不增加 storage binding、GPU pass 或全屏附件；既有 host
65,536-ray 容量下额外 hit allocation 上界 **1 MiB**，尚非实测峰值驻留或毫秒预算。

trace 对非有限位置/退化几何法线清除为故障；evaluator 检查几何/平滑法线长度、view 方向及
observer 有限性，坏输入不发布有效响应。candidate 再用三角形和射线核对 hit position 与
winding normal，正确 identity 不能授权被篡改的几何数据。CPU reference 保持同一入参/失败
契约。旧 fixture 的第二条射线移动后，新的世界位置也必须随之更新，不能保留陈旧 hit。

同时修正导出的绑定契约：state 为 group 0 的 hit/config/evaluation 与 quality uniform，
group 1 为 material/VT 及可选 bindless heap，group 2 为合并 execution table。删除已经不
存在的独立 execution plans/programs、hit attributes 和 trace rays evaluator binding 名称；
direct heap/sampler/generation 改为真实 binding 3/4/9，不保留 `u32::MAX` 占位。portable
material 有七个稀疏 binding，bindless 有十个；Null descriptor 门禁同时核对两种能力档。

多维评估：性能以每射线 16-byte 代价保留完整 f32 几何，避免追加绑定/dispatch；效果修复
位置相关程序与几何侧约束，保持既有传输近似；易用性让公开 ABI 反映真实资源；维护性由
shared stride 和 descriptor 门禁守护；扩展性为点光方向、距离和 ray footprint 留下正确输入；
迭代性明确 ABI2 重编边界且删除旧 API；健壮性覆盖非单位射线、逆绕序、字段篡改与 miss；
安全性在 producer/consumer/candidate 分层校验且不新增 unsafe。真机证据见核验文档 §8.37。

本轮严格 Metal trace/evaluator/candidate 门禁 **47/0**（14 项硬件、33 项 CPU/descriptor），
Native 分层 **6/0**；当前共享工作树默认主帧 **10/0**，含并行 mip 用例的最终修正版。
其纹理反馈实现与 fixture 保持独立提交归属，不扩大为本节已实现真实场景 GI 的证据。

该增量没有把 GI 的单位探针照明替换为真实场景光源。ray footprint/LOD 仍显式 unknown，
没有把零足印冒充已知足印；完整 view 矩阵/目标像素上下文、共享阴影覆盖、完整层间传输、
独立 PT 图像、作者工具、第二后端与性能预算仍开放。命中几何正确是这些开发的前置条件。

#### 17.7.18 Native 真实页反馈、NPOT mip 与过滤（2026-12-02）

默认 RenderApp 现在在 Cleanup 从实际已提交的相机 GBuffer 采集 VT 页需求，经同一 RHI/队列
上的辅助 RenderGraph 和有界异步 readback，在下一 PrepareAssets 送入原驻留调度器。多视图
共享一份最多 4096 条的采样预算，需求排序去重以稳定 quiet-frame 计划；超过预算时轮转视图/
纹理行窗口，不改变材质求值拓扑。没有图片或只有单 mip 时不创建反馈 GPU 资源。

反馈同时读取 canonical headers、texture rows 与光学参数 span。header.texture_count 只是
基础表面前缀；层栈必须使用经过版本、范围、owner、generation/revision 和 texture offset
核对的完整纹理计数，不能把零前缀当成无纹理。shader 字节 stride/offset 来自 Rust ABI，
独立反馈 pass 使用四个 storage binding，不增加既有 composite 的 Metal binding 压力。

提交时冻结 device/owner/heap/source 身份，迟到 readback 继续交给原 scheduler 做 stale 拒绝。
两个缓存槽只在没有 graph、ticket 或 completion callback 引用时复用；resize/hot reload 则
替换 idle 槽。反馈图持有 material snapshot，复制后再次 seal 相机 target 生命周期。RHI
readback 不做同步等待；辅助图遵守 runtime 原有 submission pacing，不能把物理复制完成当成
Prism completion proof。静止帧复用 feedback buffers/bind groups，尚无毫秒预算结论。

RHI extent、图片生成器、PNG 预检统一为 `max(base >> mip, 1)`。NPOT 边缘按精确面积权重
归入目标纹素，保留 sRGB 线性光、normal renormalization 和 alpha policy；常见偶数 2×2 有
快路径，生成前预检完整字节/level 预算。mip artifact 升为 schema 3，PNG importer/settings
升为 4，旧 ceil 产物必须重建。采样超出源最大 LOD 时钳位真实尾 mip，不请求不存在的 mip。

严格 Metal 主帧 **10/10，零跳过**：新增用例从六张真实 NPOT 图片、默认发布/抽取进入细页
反馈，验证两种层序、8×8/16×12/32×32、图片尺寸热替换、延迟 completion 与 UV×32 的尾 mip。
共 12 张完整图像对照，保持 response 0.003 / HDR 0.004 门限，并要求所需细页实际驻留、
输出可区别于仅尾 mip；quiet 帧不新增反馈 GPU batch。材质 all-targets **1082/0**，app
material **203/0**，RHI **99/0**，image **28/0**，PNG SDK **15/0**、导入单测 **4/0**。
详细命令、失败修正和证据边界见核验文档 §8.38。

该结果是 opaque camera GBuffer 的有界反馈与单 mip 线性 atlas 采样；完整多材质/semantic/
sampler、trilinear/anisotropic、透明/阴影、真实场景 GI 与 ray footprint、独立 PT、作者工具、
跨设备和 P50/P95/P99 预算仍开放，不将所测矩阵扩张为完整材质系统完成。

##### 17.7.18.1 NPOT 粗页回退与普通 VT 消费修正（2026-12-02）

CPU 材质页查找与 Native/GI 共用 resolver 现在保留原始 UV 和源尺寸，每个候选 mip 使用
该级实际 floor extent 重新计算页坐标与页内 UV。删除 shift-only helper/旧 resolver 参数，
部分末页及 UV=1 保持真实边界；一次最多检查源的 32 级，不新增 GPU binding 或 pass。
原有按二分父页计算的路径会在 NPOT 上命中相邻页或错置页内采样，即使该页已经驻留也会
产生错误画面；不能以尾 mip 常色或页表命中来代替空间正确性。

驻留规划使用 u64 的归一化区间比，为请求页的每个粗 mip 计算最多 2×2 个覆盖页，按完整
覆盖组预算准入，并保留已准入祖先。删除 `UnresolvableTail` 限制，合法完整 NPOT 链在
page_size=1 时也可发布尾组；单 key 的 unmet fallback 只报告能覆盖整个请求页的 resident
粗页。页表/key ABI 不变，源尺寸不进入另一套缓存身份。普通 non-bindless
`sample_texture_slot` 也已移除提前返回语义默认值的分支，source-backed VT 到达真实 resolver。

新增默认主帧门禁读取普通 Unlit 彩图，以及六张奇数尺寸图片在 12 页预算下的两种层序、
page_size=1/8。独立 source-mip bilinear oracle 比较完整 response/HDR/ID，并要求确实消费
有空间变化且旧二分坐标会错置的粗 mip，维持 0.003/0.004 误差。实跑结果见核验报告
§8.38.1；当前作者 sampler 仍未完整传入 VT，trilinear/anisotropic 仍是开发缺口。

#### 17.7.19 GI 解析入射光与 evaluator ABI3（2026-12-02）

默认生产装配在 material snapshot 捕获后，将当前 `ExtractedLightingInputs` 通过
`with_scene_lighting` 配给 GI evaluator。捕获状态默认 unavailable；生产不能隐式获得白色
单位探针。`NativeGiIncidentLighting::Analytic` 借用本帧方向光、点/聚光与 NPR 控制，Rust
生命周期限制借用范围，准备时打包到既有执行表的紧凑 suffix。单位法向探针只在 `cfg(test)`
中显式选择。Native evaluator ABI 升为 **3**，原 `flags` 删除，现行字段为 `lighting_mode`；
材质 header ABI9、optical v3 和 36-word hit 几何布局保持。

suffix 为 20-word header（magic、mode、两类数量与 16-word NPR controls）加每方向光
8 words、每点/聚光 20 words。CPU 在上传前检查数量、物理范围、有限性、预留 word、
光源转换错误及目标能力；目前非空 area 输入明确拒绝。GPU 复核 suffix 范围、mode、
控制值及灯数据，坏输入不发布响应/candidate。mode 1 的零灯场景保持零入射散射，不退回
单位光；Lit/NPR/光学材质的独立发光只计一次，Unlit/Custom 仍遵守其声明的响应语义。

builtin Lit/NPR、Registered 与静态方向性 Layer/ParameterBlend 共用入射灯访问。点光方向
由真实 hit position 计算；距离平方、范围窗口、聚光锥及发布的标量 visibility 按 Native
约定消费，punctual visibility 包含在 attenuation 中。每层仍在逐入射方向组合，发光保持
独立。NPR 消费发布的 frame controls 及材质缩放，不另建一套材质公式。

性能取舍：继续占用现有八个 portable storage 槽，不新增 buffer binding、pass、全屏附件或
每实例程序。捕获不复制灯数组，已有打包 Vec 在容量足够时复用。执行表绑定保留 allocation
capacity，shader 用经过校验的 live counts 限定数据；避免灯数量改变时沿用短 binding，或
每帧创建并保留新的 bind group。graph 声明覆盖实际绑定容量。沿现行 1024/1024 灯容量，
suffix 上界为 **114,768 bytes**，包含 header，不是峰值 GPU 驻留；实际耗时还受每 hit 的
灯校验、每灯每活动闭包求值影响，尚未签发 P50/P95/P99。整个 prepare 的零分配未在此证明。

八维评估：性能采用借用、既有存储与容量复用，仍需 GPU 预算；效果关闭解析灯和暗场发光
缺口，保留既有单次层传输；易用性由默认 producer 自动配对；维护性复用 OpenPBR/NPR
primitive；扩展性将 area、环境和 per-hit visibility 保留独立契约；迭代性以 ABI3 明确重编
边界，不保留旧 flags/API；健壮性校验动态数量与损坏 suffix；安全性将配置元数据验证与
实际 texture/VT owner 证明分开，删除架构层错误的“非零 bindless slot 一律拒绝”旧门禁，
消费方仍验证真实 heap/generation/lease。没有新增 unsafe。

本节只接入**真实场景解析灯的入射数据**，当前 visibility 是已发布的 emitter 标量，尚未
从 secondary hit 重新追踪遮挡；area/IBL、ray footprint/LOD、完整 view、共享透明/阴影
coverage、完整层间传输、独立 PT 图像、作者工具、跨后端和性能预算继续开放。GPU fixture
与默认装配代码接通不等于完整默认场景 GI 验收；证据范围见核验文档 §8.39。

#### 17.7.20 同代作者 sampler、过滤与有界反馈（2026-12-02）

材质 ABI 升为 **10**。纹理行从 8 words/32 bytes 扩为 **12 words/48 bytes**，追加
`MaterialSamplerPolicy` 的 flags、LOD min/max bits 与 anisotropy cap；header 仍为 31 words，
光学参数仍为 v3。旧 ABI9 reader 不保留。实例 batch key/content hash、registry 原子更新、
Rust/WESL/CLST mirrors 与 shader package 缓存身份同步；共享分层 bridge 的 ABI 常量由 Rust
生成，不再手写版本号。没有新增 storage binding、GPU pass 或全屏附件。

默认 Image sampler 现在经 source capture、immutable token、completion publication 和同代
texture row 进入 Native/GI 共用采样器。sampler-only 更新共享源像素 Arc，策略变化换 token；
非法 flags、比较 sampler、NaN/反向 LOD 及非法 anisotropy 组合显式拒绝。GPU image prepare
在分配前拒绝非法颜色 sampler；硬件 border 能力在 RHI 明确报告，普通 wgpu 设备仅在
adapter 支持时启用，受限设备仍遵守显式能力请求。未使用的 W 寻址与 border color 不改变
2D 采样语义，也不强行要求硬件扩展。

scalar-LOD 路径支持 nearest/linear min/mag、nearest mip 的四舍五入、双 mip 线性混合、
LOD clamp，以及逐轴 clamp/repeat/mirror/border。页内线性快路径使用一次硬件过滤；页边界
及源边界逐 texel 寻页，包含 repeat 的另一侧页和 border 的半 texel 混合，不依靠上传 gutter
猜测作者策略。缺页按实际源尺寸逐级回退，整数 LOD、尾 mip 与相同回退 mip 不重复双采样。

反馈每逻辑 pixel/row 最多八条，仍共享 4096 条 GPU 总预算；记录必要的双 mip 和四 texel
邻页，border tap 不请求页面。stratum 内轮转避免细小页永久漏采，CPU 仅在完全相同的
device/owner/heap/source origin 下累计最多 4096 keys，按真实观察帧保留 32 帧并确定性淘汰。
迟到请求不能重新盖章，来源变化清空工作集；静止帧复用 batch，采样相位不进入缓存 key。

主帧门禁覆盖十二种 Image 策略和非法热更恢复，对照完整 response/HDR/ID；min/mag 选择
发生在 sampler LOD clamp 后、可用 mip 索引钳位前。sampler-only
更新保持 slot、pipeline IDs 与 execution epoch，并读回证明被保留的旧 GPU 纹理行没有
被覆盖。验收结果见核验报告 §8.40。当前只有 scalar footprint；anisotropy cap 的合法传递
不代表方向性各向异性过滤已完成。完整 ray footprint、材质/semantic/透明/阴影矩阵、独立
PT、作者工具、多 backend/adapter 与 P50/P95/P99 继续开放。

#### 17.7.21 共用几何覆盖、Native Masked 与 dissolve（2026-12-03）

`prism_render_shading::evaluate_material_coverage` 与无资源绑定的
`material_coverage.wesl::prism_material_coverage` 提供同一覆盖契约。输入为材质 render class、
采样后的 base alpha、geometry opacity、显式 optical coverage、cutoff、动态 dissolve 和实际
surface UV；非有限/越界输入显式无效，不用 clamp 把坏材质改成合法表面。source opacity
保留为独立载荷，不把几何覆盖、BSDF 混合份额或光学透射相互替代。

- Opaque/TwoSided 保持现行二值光栅分类，base alpha 仍可作为载荷；dissolve 做几何裁切，
  显式 optical coverage 的非零份额保留，不擅自把分层 `Coverage(0.25)` 变成 alpha test。
- Masked/MaskedTwoSided 对 sampled alpha × geometry opacity × optical coverage ×
  dissolve coverage 做 cutoff（等于 cutoff 时保留）。零覆盖和完全 dissolve 即使 cutoff=0
  也不保留。Transparent/Transmissive/Additive 的共用函数返回覆盖份额，不能据此宣称这些
  队列、折射或 OIT 已实现。
- dissolve 使用既有 96-cell 量化哈希和 0.12 边宽。Scene 的 `dynamic_mask.wesl` 也委托同一
  material WESL kernel；CPU 保留已有 dynamic 参考。共同单元不含照明公式、绑定或帧状态。

Native Surface encode 的 geometry/material 两阶段先计算一次真实导数，再统一执行覆盖
discard，不为被裁掉的像素写 normal occupancy、depth 或 material ID。Masked 的坏 texture
contract 同样不生成覆盖；albedo alpha 仍存 source opacity。背景 ID 的实际清屏值为 0，
normal alpha=0 才是无表面的权威判定，不能把有效 material index 0 当空洞哨兵。

GI 在照明求值前先拒绝公共参数已判为空洞的命中，optical 求值后再校验其显式覆盖；不能把
动态 dissolve 或零覆盖的响应写进 candidate。非零 optical fraction 保留原语义，不截断
既有分层输入。该增量没有增加材质 ABI 字段、storage slot、GPU pass、全屏附件或数值
更新专用 PSO。移出重复的 raster 导数计算，空洞跳过后续 GI BSDF/光源循环；GPU 时间和
分层/透明矩阵仍须独立测量，不能从源码推导 P50/P95/P99 已达标。

八维取舍：性能复用现有采样/资源和静态程序；效果使 Masked 与 dissolve 的可见几何一致；
易用性使用现有 class/cutoff/dynamic API；维护性让多个 GPU 消费者共用 kernel；扩展性保留
光学覆盖份额与传输独立；迭代性不新增旧 ABI/API 兼容层；健壮性检查非法输入及数值更新；
安全性在写 geometry/response 前拒绝无效覆盖，不新增 unsafe。

**仍未关闭的开发缺口**：GI 空洞目前使当前命中无效，尚未继续寻找后方下一交点；真实
secondary-hit 阴影遍历、透明边界/介质传输、完整光学根覆盖进入 Native depth/shadow、
跨传递的随机/部分覆盖估计器与 ray footprint 仍需接线。CPU helper、raster discard 和局部
GI candidate 清零不等于完整 visibility query 或 L2 完成。硬件与回归记录见核验 §8.41。

#### 17.7.22 sampler 元数据发布复用已完成 atlas（2026-12-03）

Native VT 现在分别保存不可变的像素/布局内容身份与 sampler publication 身份。只有对当前
合法 source 的 sampler 修改可以继承内容身份；图片像素或布局变化、移除后重注册、显式
替换 source、heap incarnation/slot generation 或设备变化均不继承旧上传资格。普通
publication 和 pending completion 仍验证精确 source token，不能用相同内容绕过取消或
提前发布未完成上传。

复用要求 active atlas 已完成发布，全部选中 source 的内容、图片身份、heap/slot、纹理行
几何以及完整 page→physical-slot 映射一致。验证全部通过后，由同一 registry 事务更新
sampler 行并递增 publication generation；atlas、page table 和 config 不变，不生成 tile、
不执行 VT decode/pack、不写 atlas/table/config、不提交上传或登记新 fence。材质 GPU 行
继续通过既有快照/COW 同步；旧帧保留旧 sampler 和旧 generation，可共享不可变 atlas。

反馈 origin 按精确内容身份认证，sampler-only 修改保留已有合法细页需求；pending 上传的
身份仍按完整 publication token 认证。内容或 heap/slot/设备更换立即使旧需求或完成证明
失效。新路径保留原有容量、背压与回收契约，没有新增材质 ABI、binding、pass 或全屏附件。

默认 Native 主帧门禁使用六张真实作者图片，观测实际 queue texture writes：三轮 sampler
更新不上传 active 或 inactive atlas，完整 response/HDR 与独立 CPU oracle 一致；随后在
同一 Image ID、尺寸和 sampler 下修改真实像素，必须重新上传 padded tile 并改变图像。
背景/裁切像素的零 footprint 也不再给合法 material 0 生成伪反馈；真实 UV=0、正 footprint
仍可请求该材质的页面。具体命令、失败及最终结果见核验 §8.40.1。

性能边界：图片事件捕获仍会比较像素，重规划仍有有界 CPU 工作，材质行仍需同步，通用
GpuImage prepare 仍可能上传 direct image；本增量只证明所测相同驻留下的 VT 上传消除，
不是全链零分配、零上传或毫秒预算签发。改变采样策略而确实需要新页面时仍走正常上传。
方向性 footprint、完整 ray LOD、coverage 的细页自启动与穿洞续追踪、完整传输/作者工具、
跨 backend/adapter 和 P50/P95/P99 仍须完成，材质重构整体保持未完成。

#### 17.7.23 Native UV Jacobian 与有界方向性过滤（2026-12-03）

Native Surface encode 在 coverage discard 前计算真实 `dUV/dx`、`dUV/dy`，按实际 RGBA16
格式量化后供本次光栅采样、deferred composite 和反馈消费。既有 Material-A 平面改存
`(du/dx,dv/dx,du/dy,dv/dy)`；emissive/metallic 从已经存在的完整 shade-time texture fold
取值，B/C 的其他紧凑通道继续按原格式消费。没有增加 MRT、全屏分配或 GPU pass，material
raster 的 32-byte/sample 上限保持。Material-C 高字节新增 bit4，必须连同 surface/texture
valid 位存在，reserved bits 必须为零；旧 A 平面和旧 C 有效位明确拒绝，不保留兼容读取。

`material_texture_footprint.wesl` 是无资源的共同计算源，材质 WESL 导入它，独立反馈 WGSL
直接拼接同一源码。cap1 保留既有 scalar LOD 和一次中心采样；cap2–16 使用实际源图尺寸
把两个屏幕导数转成 texel-space 长度，选择较长轴，以有界 major/minor 比求 LOD，再沿
原始 UV 方向放置 `ceil(ratio)` 个等权中心对称 taps。有效 major/minor 至少为一个 texel，
完全放大时只取中心一次，不因小于一个 texel 的轴比放大采样成本。该模型与 CPU `RayDifferential`
和 `anisotropic_taps` 对拍，是屏幕轴近似；不将它声称为精确椭圆/EWA 积分。每个 tap 分别
执行作者寻址、LOD clamp、双 mip 和页回退；严格层只在全部 tap 合法时成立。均值限制于
已验证输入 texel 的凸包，消除非二次幂 tap 数导致 alpha 稍大于 1 的舍入错误，不把非法
作者 opacity 或无效纹理改成合法材质。

颜色 semantic 的双线性、mip 混合和方向性 tap 平均在 linear-light RGB 中进行；alpha、
normal、variance 与其他数据通道保持线性数值。公共 texel/fold 边界继续使用显式的编码
约定，不能把编码 sRGB 的均值再解码冒充光能平均。共用 UNORM atlas 的颜色行不能使用
编码空间的硬件双线性快路径，必须解码各 texel 后混合；normal/data 行仍可使用页内硬件
过滤。方向性循环直接累计 linear texel，避免每个 tap 反复编码。该修正的额外解码、编码
和颜色寻页成本计入实际采样路径，不以“无新附件”推断没有成本。

Native 的 `Rgba8Srgb` source/layout 身份仍保留，但 atlas 物理纹理使用 `Rgba8Unorm` 保存
原始编码字节，避免硬件 sRGB view 先解码后软件再次解码；同源 normal/data 行也按自己的
semantic 解释原始字节。直接 bindless sRGB image view 的原始字节/transfer 元数据契约
尚未闭合，当前物理图像证据不外推到该格式路线。

Registered/optical 的几何函数 ABI 同步加入 `uv_gradients` 与 `gradients_valid`；Native
传真实数据，CPU adapter 只在 valid1 且有限时构造方向足印，GI 继续显式零/valid0。该函数
ABI 的源摘要随字段变化失效，材质表 ABI10、48-byte texture row 和 GI buffer ABI3 未变。
未知 ray footprint 的 scalar 路径仍是明确的近似消费者；完整 ray LOD 和续追踪继续开放。

反馈为既有 A/C 纹理增加两个只读 binding，在消费 A 前先解析 C 的高字节。cap1 的原像素/行采样
shape 保持；只有存在方向性行时才按最大 cap 为每 lane 预留 `8×cap` 条记录，一次请求
全部实际 taps 的双 mip/邻 texel 页。全局仍最多 4096 条、两个异步槽、最多 4096-key 同源
工作集；不新增 tap phase。cap16 至多 32 个逻辑 lane，采样覆盖密度相应降低，32 帧 TTL
与稀疏/大视图的长期稳定性仍需专门验证，不能把有限 fixture 收敛推广到所有场景。

本增量的性能上界是每材质行至多 16 个逻辑纹理采样，各采样仍承担既有滤波和 resolver
成本，不能换算成固定 16 次硬件 fetch。feedback uniform 为 48 bytes，多绑定两个已有
平面；没有新全屏附件，不代表没有额外读取/ALU 成本。默认主帧、共享 kernel、非法数据和
热更/旧快照的实际证据见核验 §8.42；生产 P50/P95/P99、跨后端/adapter、完整材质矩阵、
GI 传输和作者工具仍须独立完成，本节不关闭完整 L0–L3。

#### 17.7.24 Masked 粗 mip 细页反馈自启动开发（2026-12-03）

现有最终 GBuffer 反馈无法看到被粗 mip 全部裁掉的 Masked 表面。新增有界、按绘制项
分区的 discard 前需求 stream，收集真实 UV、footprint、方向导数和材质代际；随后沿
既有异步反馈、同源校验、scheduler 和 upload/publication 进入后续默认主帧。不写需求
预填充到最终材质附件，避免被可见背景覆盖；重叠冷材质拥有各自分区。

普通 Opaque 和无多 mip VT 的材质保持原路径。每帧最多入选 32 项、每项 32 条，stream
48 KiB、uniform 8 KiB；16 个像素相位与绘制项 cohort 轮转。仍在飞行的 owner 不复用，
不扩大既有 4096 条页反馈、两个 readback 槽和同源工作集上限。compute cache 先填满
现有两槽，再按空闲 LRU 替换，避免 stream 轮转或图片更新后每帧重建 bind group。

生产者变体必须有明确的代码/入口/绑定身份。原冻结 selection 在 renderer recipe 准入前
校验，不能把新入口混入旧 ModuleId，也不能靠伪造固定功能状态绕过校验。宿主生产者
只声明自己的单一排列，材质 response 的排列和数值不复制相同光栅程序。

有界 owner 与准入基础已提交 `7819b4bc7b`，缓存修复已提交 `b92db13a32`；默认主帧接线
现已实现，依赖 `fed7719acf` 的 UV footprint 内核，并包含必需的 canonical draw binding、
UV1 admission 与 paired-raster provider 契约。接线重编后完整主帧 **25/0**、反馈与缓存
**33/0**；producer **15/0**、draw 筛选 **7/0**。五项 Masked 读回最终 **5/0**，
包括所有粗 mip 低于 cutoff、可见背景、两个独立图片源重叠，以及同 Image identity
更新后孔洞移动；稳定驻留与热更后连续八帧没有新增反馈资源，原像素阈值保持。
详见核验 §8.43 和 `prism_material_masked_feedback_implementation_zh.md`。

该增量不关闭完整 optical 根覆盖的 depth/shadow、GI 穿洞续追踪、透明/介质传输或
完整 L0–L3；固定字节上界和稳定帧分配计数也不替代 GPU 时间、跨后端和 P50/P95/P99。

#### 17.7.25 直接材质纹理的原始视图与显式颜色转换（2026-12-03）

`GpuImage::view` 保留作者格式的硬件 transfer；材质统一通过 `material_view()` 取得没有
硬件 sRGB 解码的视图。RGBA8/BGRA8 sRGB 图像在同一纹理上多建一个匹配的 UNORM view，
其他格式复用默认 view，不克隆像素、不增加纹理分配或上传。RHI `without_srgb()` 保持
通道顺序与字节布局；图片prepare显式申请 `RAW_SRGB_VIEW`，wgpu仅为该标志登记兼容格式，
普通sRGB渲染目标不改变分配策略，不放开任意重解释。
导入的外部纹理仍须由其原始创建方提供相应 view-format 能力。

材质 heap 数组和 referenced-image cache 选择同一个 raw view。texture/slot/generation/
sampler 身份保持原契约，材质表 ABI10 与48-byte行不变。`ImageResourceTransaction` 同时
托管两个 view，失败回滚不影响旧发布；成功替换和 RenderAsset unload 均释放额外 view，
线性图像不重复释放别名。默认图片消费者继续使用作者 view。

直接采样的颜色/数据路径共用 `material_direct_sample_linear`，heap wrapper 先验证索引、
generation和sampler发布再传入真实纹理；单纹理消费者可调用同一函数。所有semantic先检查
sampler、UV范围与LOD有限性。全部semantic显式执行sampler clamp、nearest mip四舍五入
或双mip混合，避免后端explicit-LOD nearest行为不同。颜色逐texel解码后过滤；data/normal
仅在min/mag一致且所选整数mip不被硬件fractional clamp改变时使用页内硬件过滤，其余用
同一checked texel路径，alpha保持线性。没有维护第二份测试算法或未调用的旧入口。

CPU门禁核对raw view选择、快照ID、替换、回滚与资源计数；严格Metal门禁以生产GpuImage
创建的真实sRGB/raw views调用同一直接采样函数。它们能验证单纹理及transfer契约，不能
把本机缺少bindless能力的数组索引/代际整链硬件门禁记为通过。实际结果见核验§8.44。

性能成本是每个准备的sRGB图片多一个view对象，已有纹理和mip字节仅上传一次；view在
prepare冷路径创建，查询和稳定帧绑定复用不做转换或分配。GPU颜色过滤成本沿§17.7.23的
逐texel解码与有界tap计算；data双mip最多两次页内硬件采样，特殊clamp/min-mag组合需显式
texel过滤。此项不签发显存峰值、时间戳或P50/P95/P99，
不关闭完整材质/传输矩阵、GI ray footprint/续追踪、作者工具、独立PT整图或多设备验收。

#### 17.7.26 GI 最近有覆盖交点的 CPU 参考（2026-12-03）

`trace_covered_reference` 在既有 packed-BVH 遍历内先判定 coverage，再决定是否提交最近
交点。合法 Hole 不缩短原射线区间，Invalid 保留为阻挡的不确定边界并继续寻找更近表面；
输出明确区分 Hit、Miss 和 InvalidMaterial。它处理共面和相邻 f32 距离，没有 epsilon
推进、累计距离或小透明层数截断。材质/执行 proof 与插值先验证，插值退化不能伪装成洞。

11项 CPU 门禁包括实际共用 Masked/dissolve/optical 零覆盖、NaN、80层、共面/ULP 间隔
及无效数据的前后遮挡关系。几何 `trace_reference` 继续保留其单独语义；既有 trace /
evaluator / candidate 严格 Metal **67/0**，含上述11项和原GPU几何golden，ABI未改变。

**GPU 空洞续追踪仍未实现**：当前GPU仍在首个几何 hit 上清除未覆盖 candidate。后续
采用 accept-before-commit 并处理 Portable storage 上限、共享采样、上传/别名/所有权和
工作预算；不能用 CPU oracle 或原 GPU 通过替代新路径。深化设计与剩余门禁见
`prism_material_gi_coverage_continuation_zh.md`，核验见 §8.45。

#### 17.7.27 GI 场景单 allocation 与三绑定遍历（2026-12-03）

Native trace 的 nodes/triangles/secondary attributes 合并为同一 GPU allocation，保留各自
对齐区间和实际长度。16-word、内部版本1的 prefix 描述区域 offset/word count/record count；
GPU 在遍历前验证 magic、版本、总范围、区域顺序/非重叠、stride/count 和预留字。失效输出
hit state2，不伪装成 miss。材质 ABI10、evaluator ABI3 和36-word hit均不变。

单绑定可容纳的 live scene 使用 scene/rays/hits 三个 storage binding；较大场景仍以三个
精确子区间绑定同一 allocation，保留五绑定遍历路径，不截掉几何。即使保留的物理 allocation
超过单绑定上限，缩小后的 live scene 仍可绑定有界前缀重新进入三绑定路径。三绑定路径和
分区路径共享相交、插值与命中输出代码；candidate 继续绑定精确 triangle/attribute 视图。

每区域容量独立增长，接近 max_buffer_size 时先去除预留容量，再决定是否拒绝；总 allocation
不再二次向上取整。单区域用 storage-binding limit，总体用 max-buffer limit，offset 使用
真实设备对齐。当前 caps 下无法容纳的整体 allocation 显式拒绝，不静默丢弃任何 primitive。
scene_bytes 是实际物理容量，nodes/triangles/attributes 字段是其中的区域容量，不能重复累加。

静态输入继续按既有 scene identity 缓存上传，普通帧不复制 BVH。整块绑定在区间迁移时复用，
candidate 缓存则同时核对 allocation、offset 和实际长度；大→小→中场景覆盖旧尾部隔离。
现有 trace pass 的有序提交和 retired-allocation 生命周期保持，复制 recorder 不构成不可变
frame snapshot。覆盖遍历还需显式接入共享材质/VT、光学根 coverage、预算与提交 owner。

本增量只是 GPU covered traversal 的资源前置，**尚未实现空洞后的 GPU 下一有效交点查询**。
三绑定不等于完整覆盖、透明/阴影/介质传输、独立 PT 或性能预算通过。验证见 §8.46。

#### 17.7.28 光线微分与镜面足印传播（2026-12-03）

`PathRayDifferential` / `SurfaceRayDifferential` 已实现方向归一化、真实三角形求交、插值
法线和 UV Jacobian 的解析导数；相机提供针孔及固定 lens sample 的薄透镜微分。理想
反射和 Snell 透射保留同一采样轴，调用方可提供求过导的 shading normal。UV rank loss
是合法已知足印，NaN/溢出、退化几何、全反射、临界奇点和不可确定透射侧分别拒绝。

GPU 无资源核心与 CPU 按同一契约验证；切向 Snell 形式修复 Metal 临界折射的实际分歧。
相机 **16/0**、独立 f64 差分 **22/0**、材质 all-targets **1103/0**，最终严格 Metal
组件 **3/0**，其中1项硬件用例覆盖942组、六阶段和12种足印计划。原始失败及证据见核验
§8.47，详细契约与性能边界见 `prism_material_ray_differential_implementation_zh.md`。

默认 GI ray/hit ABI 仍未携带这些字段，未将该组件结果签发为 GI 生产 LOD、normal-map
采样函数的自动求导、粗糙散射传播、独立 PT 整图或完整 L0–L3 完成。

#### 17.7.29 Native GI 显式足印与真实梯度采样（2026-12-03）

显式receiver位置/法线导数已进入生产host cosine raygen，并在同一sample维度下求出
origin/direction导数。单位ray保留producer base bits；真正跨越frame图表seam的输入拒绝。
trace在实际world triangle与UV上求足印，candidate重新核对原ray/geometry，evaluator将同一
UV Jacobian用于base、layer、Registered、texture/region mask与glint UV area。unknown
无纹理输入可求值，实际纹理读取明确拒绝，不再用LOD0替代未知。

Native evaluator仅支持ABI4、28-word ray/44-word hit；材质ABI10、48B纹理行、MRT和binding
数量不变。附加payload的known/reserved/finite/单位及切向约束由CPU/GPU共同检查；GPU
切线也按CPU hit contract投影到法线切平面。没有旧stride或ABI3兼容reader。

严格Metal完整trace/evaluator/candidate **87/0**，完整默认非空主帧 **25/0**；独立数值
**23/0**、cosine raygen **13/0**、evaluator ABI **6/0**、material all-targets **1107/0**。
这些是共享树结果，含并行coverage工作，既不全计GPU也不签发干净HEAD。证据及首轮失败见
核验§8.48，契约与性能边界见 `prism_material_ray_differential_implementation_zh.md`。

在65536条host rays下，ray/hit逻辑GPU存储分别增加4MiB/2MiB；稳定scratch/scene容量复用
有门禁，candidate重算仍增加ALU。自动raster/camera receiver提取、GI page demand、完整
多事件/介质传输、不可变GPU帧owner、第二backend/adapter和生产性能预算仍未关闭。

#### 17.7.30 独立光学几何覆盖源码与成对发布（2026-12-03）

光学程序现在可以同时发布完整 response 和独立 geometry-coverage 两份静态源码。覆盖入口
只有 surface/custom/program 输入和 `RegisteredOpticalCoverage { coverage, valid }` 输出，
没有 lighting/view 参数，也不以完整响应的 RGB、transmittance 或 alpha 推断几何。源码
生成复用相同参数块、owner、纹理分区、逐层采样与 ParameterBlend 校验，Layer/Mix/Coverage
组合发生在参数求值之后；不会调用 BRDF pre、逐光内核或 Fresnel/吸收 beam 求值。

源码目录按完整 response/coverage 二元组进行精确共享。response digest 只是查找提示；
同 response、不同 coverage 不得共用 source owner。旧快照保留原二元组；重复注册成对
相同源码不制造 publication，冲突和空 coverage body 在发布前拒绝。作者资产的 transport、
静态 directional 和 bound directional 三种编译入口均生成对应 coverage；未发布旧的
单源码注册 API 收敛为 `register_optical_program_with_sources`。

允许明确的 response-only 源用于现有响应消费，但 visibility 不能借此推测 coverage：
缺少 coverage 的 dispatcher 返回 invalid，没有完整 response fallback。编译报告单独
列出 `OpticalCoverageSourceBytes` 并应用目标预算；两份 body 各保持64KiB上限。

零覆盖必须与 invalid 分开。真实 GPU 查询已覆盖零/分数覆盖、Layer/Mix/运行时参数混合、
逐层纹理 alpha、缺失入口，以及零 mask 下的错误参数 owner/缺失纹理足印。测试通过 RGB
通道观察两个返回字段，仅是诊断编码，不是用 radiance 推断生产可见性。详见 §8.49。

覆盖入口仍共享逐层完整纹理 fold/法线准备，尚未裁剪非 alpha 采样，不声明每候选只读一次
alpha 或已取得时间预算。GPU accept-before-commit 与大场景 covered traversal 仍未接入；
完整 scene/state owner、分数覆盖估计器、阴影/透明/介质与独立 PT 继续开放。另需修复既有
静态终端只用 geometry_opacity、运行时采样终端还乘 base-color alpha 的差异，再签发同数据
跨模式 coverage parity；本轮复用现有响应规则，没有把该差异写成已解决。

#### 17.7.31 光学终端 alpha 一致性与零覆盖响应（2026-12-03）

静态 directional 完整响应、独立 coverage、bound 逐层采样及 CPU optical 转换统一采用
`geometry_opacity × sampled_base_alpha`。两个操作数先独立验证 finite 和 `[0,1]`，再相乘；
零 opacity 不能掩盖非法 alpha，零 root mask 也不豁免终端校验。参数混合先插值原始 opacity
和采样后 alpha，再求乘积；不能 lerp 两个已乘好的 coverage，也不能除以 opacity 恢复 alpha。
该规则关闭 §17.7.30 记录的静态/运行时终端差异，普通拥有者 Opaque 的 source alpha 仍是
payload，不改变其 render-class 分类或将显式分数 coverage 隐式变为 alpha test。

CPU `LayeredTerminal::from_sampled_parameters` 接收已采样参数和世界空间帧，复用 checked
标量 helper，保留未预乘的颜色、发光及 beam；完整 BSDF/帧验证仍归 prepare。Native 和 GI
使用单一 `OPTICAL_RESPONSE_ABI` 中的资源无关 WGSL helper；GI WESL 的 fail-closed 声明
在运行时由同一 helper 正文链接替换，避免各 pass 手写不同规则。终端参数更新在写回前校验，
失败保留原参数块。静态 body 和完整 link 源码身份随语义变化更新，没有保留旧执行入口。

默认 Native composite 额外修复：有效 optical coverage 为零时，response 和 HDR 都保持零，
不允许零 alpha 的 RGB/发光继续写入；非有限或越界 coverage 同样拒绝。非零分数 coverage
只写入 coverage 通道，RGB 不乘该份额。本节不改变已栅格化深度/identity，也不宣称已经
解决遮罩后方表面、透明排序或分数覆盖估计器。

验证包含静态/bound 完整响应与独立 coverage 的物理 GPU 对照、非法操作数，以及作者
双涂层资产经默认主世界发布后的逐像素 response/HDR、零覆盖和静态/bound 图像比较。
参考使用 CPU 同一单次传输近似，不能当作独立 layered PT；结果和首轮失败见核验 §8.50。

八维取舍：性能只增加有界标量校验和乘法，不新增 binding、pass、全屏附件或 CPU 热路径
分配；效果修复跨模式 coverage 与零覆盖漏光，保留现有传输近似；易用性使相同作者值跨
静态/实例模式一致；维护性将公式收口到共享 helper；扩展性保持参数/响应/覆盖边界；迭代性
依赖当前编译产物重建，无旧 API 双轨；健壮性保留合法零与 invalid 区别及更新事务；安全性
在乘法前拒绝 NaN/Inf/越界值，不新增 unsafe。GPU 时间、驻留峰值与 P50/P95/P99 仍须实测。
GPU 穿洞遍历的生产接线及其 scene/state 所有权另行交付；本节不关闭阴影/透明/介质、完整
层间传输、独立 PT 整图、作者工具与多 backend/adapter 的 L0–L3 门禁。

#### 17.7.32 Native GI 有覆盖交点的单次 GPU 遍历（2026-12-03）

提供 Native 材质输入的 trace 在同一次 BVH walk 中执行独立 coverage 查询。合法零覆盖
不收紧原始闭区间；有覆盖和无效材质都参与最近阻挡选择，共面时 invalid 优先，严格更近
的有效表面可覆盖远处 invalid。没有 epsilon 原点移动、按三角形数量展开的 host dispatch
循环或透明层数上限。几何查询仍保留独立含义；生产材质路径不降级为几何最近命中。

`native_prepare_hit_context` 共用精确身份、执行表、参数、纹理、几何帧和足印校验。
`native_query_hit_coverage` 不读照明或调用完整光学响应；只有选中的有效交点进入原有
response evaluator 和 candidate pass。缺少独立 coverage 的 response-only 光学程序
明确 invalid，不能把不可见性猜成白色/默认覆盖。合法空洞的 miss 与错误候选的 -1 可见性
保留区别；分数覆盖只保留几何边界，不借此宣称无偏透射估计器。

三份 canonical scene words 以 `Rgba32Uint` sampled `D2Array` 保存，`textureLoad` 精确
取回原 u32，再按原契约 bitcast；节点、三角形、插值及足印数学复用既有 kernel。逻辑范围
在读取前校验，padding 不成为几何。checked extent 依设备纹理尺寸/层数分层并平衡行数，
避免单个 storage binding 强制合并原 split 场景。此变体与原 evaluator 使用相同 storage
数量（non-bindless 8，bindless 9），另占三份整数 sampled texture 和一个16B uniform；
不增加图 pass、MRT 或材质 ABI。新增几何纹理和 coverage 输入由 Native graph 显式声明读取。

生产借用并持有原始 `Arc<GpuBvhBuffers>`，核对 view 确实来自该 owner；同一 immutable
publication 不重传，也复用完整几何/secondary 验证证明。持有 Arc 阻止原地修改和地址复用
伪装成同一内容。低层无 owner 的 borrowed 输入保留内容副本并逐字比较，变化后
同时重传原 buffer 与整数纹理，不能仅凭指针/长度跳过。上传直接借用完整行，额外 CPU
padding scratch 最多一行；整数纹理及被替换 generation 的逻辑 payload 字节和上传次数
对外统计，后端 tiling/分配对齐后的物理显存仍需另外测量。

代价包括额外 scene texture 驻留/上传、整数 texture loads、逐候选材质采样和 context
寄存器压力。当前 replaced generations 随 trace owner 及其 graph pins 保留，完整 submission 不可变性、
completion 退休和性能预算仍开放；不能从静态帧零重传推断动态场景零成本。实际门禁及
初次失败见材质核验 §8.51；独立 PT、阴影/透明/介质与完整 L0–L3 仍按各自证据验收。

八维取舍：性能以一次遍历和暖帧复用换取整数纹理驻留及逐候选工作；效果保留空洞后方
表面和共面边界；易用性由既有材质准备入口选择正确路径；维护性复用几何 kernel 和共享
material context；扩展性保持 coverage/response/传输估计器分工；迭代性不保留旧 stride
或缺失覆盖 fallback；健壮性区分 Hole/Invalid 并保留原闭区间；安全性使用 checked
尺寸及逻辑边界、精确 publication 身份，不新增 unsafe。未覆盖项仍按上述实际边界记录。

#### 17.7.33 Trace 图资源的完成期保留（2026-12-03）

`TraceGraphRecorder` 不再是 Copy 的裸命令描述。clone 保留共享资源 lifetime；主机生成的
recorder 同时持有命中 output allocation 和精确的 MaterialFrameSnapshotBundle。Native
appender 在声明 trace 之前将这些 owner 放入既有 RenderGraph external-owner 集合，录制
结束后由 GraphAllocations/FrameSubmission 持有到真实完成；不能以 callback capture 析构
或 producer 替换作为完成依据。低层图构造者使用 `retain_in_graph`，手工 encoder 使用者
仍须保留 recorder 到该队列完成；外部 candidate、quality、lighting 资源仍由各自 owner 管理。

producer 退出时，当前及已退休的 buffer、bind group、pipeline、shader、layout、dummy VT、
纹理 heap/VT lease 和 covered-trace 整数场景资源转移到一个 teardown batch。最后的
recorder/图 pin 释放后才通过原设备析构，避免 device-generation 切换或主机资源移除提前
销毁旧图对象。host output 改为共享 allocation；空输入的设备恢复仍会清除 producer 状态，
但旧 recorder 所持对象按原图生命周期回收。材质 owner 准入额外核对创建设备、真实 buffer
IDs、execution version 和 material epoch；不同设备上相同数值的 ID 不能当作所有权证明。

取消 declaration/prepared graph 可立即回收尚未提交的 batch；已录制图必须在丢弃所有
命令后显式 release，或交给 runtime 的实际 completion owner。当前既有 runtime 在未确认
完成时保留 external pins 的策略保持，不把丢失 callback 当作回收许可。

验证覆盖 clone、取消、录制后 pin、Native 自动接线、旧设备与 output 换代；物理 Metal
还在 producer 已销毁后录制并执行普通 trace 与含两个空洞的 Native covered graph，读取
真实 GPU 交点。它证明对象 lifetime，不证明任意多帧 prepare 的 upload immutability。
本节交付时同一 producer 仍要求先 submit 再 prepare；§17.7.34 后续关闭了 trace 自有
上传/几何与 host output 的提交前隔离。外部 publication 的完整快照和退休继续开放。

八维取舍：性能不新增 GPU pass/binding/场景副本，clone 只增加引用计数；每个 producer/
output 建立一次 owner，teardown batch 的锁和 Box 只在退出时使用，未证明毫秒预算；效果
保持相同 trace/材质数学；易用性由 Native 自动 pin，低层接口显式说明提交边界；维护性
复用 graph/runtime 完成协议；扩展性允许多图独立保留同一 generation；迭代性移除旧 Copy
契约；健壮性覆盖取消和设备换代；安全性不新增 unsafe，也不跨设备销毁。整体现存 retired
资源仍可能随 producer 长期驻留，不能据此签发峰值显存或 P50/P95/P99。

#### 17.7.34 Trace 上传快照与静态场景复用（2026-12-03）

在 §17.7.33 的对象保留之上，trace producer 把可写上传状态移入独立 slot：rays、
evaluator config/output、execution/light suffix、covered counts 和相应 bind group 随
recorder/图 pin 冻结。只有最后一个 reader 释放后才可重新写入该 slot；新 prepare 在
当前 slot 仍被引用时取空闲 slot 或新建分配。Native 图将 slot seal 一起移交既有完成期
owner，取消图可立即归还，已提交图仍要求实际 completion。host hit output 采用同样的
独占复用池。没有固定双缓冲假设，也不使用帧号代替 reader/completion 证明。

静态 pipeline/layout 与几何不随 slot 复制。canonical packed buffer 和 covered 整数纹理
分别持有不可变 scene snapshot；稳定 Arc publication 直接共享，borrowed source 用完整
words 比较以识别原地址修改。A→B→A 可以重新选中仍被旧图持有的 A，无须再次上传；只有
改变的场景没有可共享版本时才写入独占分配。scene allocation/texture storage 都只能在
没有 reader 时改写或增长。descriptor key 同时比较实际 range/layout、资源身份及直接
纹理 owner，避免同 ID 下的合法范围变化或 owner 更换沿用旧绑定。

代价按并发未完成快照的高水位增长：每个可写 slot 有自己的上传/evaluation/counts，
变化场景在旧版仍被读取时增加 packed buffer 和整数纹理驻留。稳定几何没有逐帧完整复制，
slot 释放后的增长旧 buffer/group 和旧纹理 lease 可回收；pipeline 历史仍沿 producer
生命周期保留。统计显式暴露 slot 数、当前/池化上传容量、池化 scene 和整数纹理容量，
这些是逻辑容量，不冒充后端物理显存、GPU 时间或 P50/P95/P99。

边界：该机制冻结 trace 自己上传的内容和 host-owned hit output；低层调用者提供的
hits、candidate/surface/quality buffer、材质/VT 内容仍须由各自 producer 保证不可变版本
与 completion 所有权。传入相同外部可写 output 不会自动变为两个独立结果。不能据此
宣称所有外部输入已获得完整 replay isolation，或完整 scene/state/材质重构已经完成。
新增反序执行、同地址修改和取消复用门禁的实际结果见核验 §8.53。

#### 17.7.35 Native 相机投影 receiver 足印（2026-12-03）

既有 GI receiver 仍是主世界提供的世界空间 sample，不将它描述为逐像素 GBuffer 提取。
`LightingTraceSceneInput` 必须选择 `LightingReceiverFootprints::Explicit` 或 `NativeView`；
移除旧 `surface_differentials` 字段与 setter。显式 unknown 不会被相机 producer 自动补齐。
NativeView 在本帧 desired targets 成功 reconcile 后，以精确 camera Entity、真实 camera-local
GBuffer extent 和已经转换到 render world 的 column-major clip matrix 形成 context。
未指定 reference camera 时要求唯一相机；同相机多个输出只有矩阵/尺寸相同时才可合并。
缺失、冲突、过期 frame/device context 均拒绝准备，不能选首个相机或旧 resize target。
注册 Texture 输出也在 trace 准备后消费真实 trace recorder。

receiver 按 canonical material slot 在已验证 BVH 中做 point query，只访问包含该点的节点。
实际三角形及插值 vertex normal 经 checked analytic producer 求导：先验证平面/重心/法线，
再对齐次投影商求 Jacobian，求逆后得到每屏幕像素的 dP，并应用完整 normal normalization
Jacobian。中间量使用 f64，输出检查 f32 overflow/非零下溢；不猜测投影类型、世界半径或LOD。
透视、正交、偏轴/剪切均使用同一方程。多个匹配三角形若有不同导数则保留 unknown；
没有匹配几何、法线不符、视锥外或奇异投影也不伪造已知零值。

缓存持有强 BVH/显式 derivative Arc，阻止同地址原地修改与 ABA；Native key 包括 camera、
matrix、实际 extent、device generation 和每 receiver 的 stable ID/position/normal/material。
frame stamp 每次认证但不进入暖帧重建键。albedo/ambient 改动不重查几何，稳定帧复用 Vec
容量并跳过 BVH query。公开 report 区分 explicit/projected/unknown、首个失败 stable ID/
原因及累计 query/projection 次数，不用缓存命中计数冒充 GPU 时间。

该增量仅生成既有 receiver 的未扰动 vertex-normal 微分；自动 raster receiver 列表、normal-map
微分、GI 页需求和完整粗糙/介质多事件仍未关闭。实际默认 App、硬件纹理采样与失效/缓存门禁
的验收结果单独记录，不将解析数学组件等同于完整全帧验收。

八维取舍：性能采用 BVH 剪枝、每点失效和容量复用，无新 GPU pass/MRT；首次/视图变更有
host 几何查询成本，未签发帧预算。效果使用真实投影和几何并保守拒绝歧义。易用性要求显式
producer，Native 自动选择唯一视图。维护性将数学、缓存和调度分离；扩展性由严格 context
承载实际视图。迭代性移除未发布旧 API。健壮性保留 unknown 和结构化拒绝。安全性无 unsafe，
只查询已验证 immutable scene，外部资源生命周期沿用既有 graph/completion 所有权。

#### 17.7.36 平滑界面的方向上下文与辐射测度（2026-12-03）

方向性 response 不再假定下层与最外层使用同一观察/入射方向。`directional_transport`
将 response DAG 按“规范节点索引＋有序界面路径”展开为 dependency-first 计划；同路径
共享求值，不同路径独立求值。ParameterBlend 的源仍只是参数输入。计划构建使用显式栈、
去重和有限 discovery budget，指数共享 DAG 在展开前受限；这不是固定材质层数上限。
CPU 可显式选择 transport evaluation budget，Native 编译还保持64KiB源码准入。

终端的参数、纹理和法线仍按源节点准备一次，方向相关的 frame/pre 按上下文生成。
每个 Layer 的 bottom scope 从父 scope 经显式 Interface 的 `eta_b/eta_a` 做 Snell
方向映射，再进入下层终端/子图。view 侧映射与预计算提出光循环，light 侧逐入射样本
映射；动态 IOR、Mix 端点法线和实例参数只更新数据，不改变路径计划或生成实例 PSO。
CPU workspace 在初始化后复用 context、normal 和 value 数组。

测度明确分账：现有直接光内核返回含下层 `n·l` 的响应，因此入射侧使用
`T_i * cos_i / cos_t`，出射辐射亮度使用 `T_o / eta²`；吸收仍沿各自折射后的物理路长。
这与只乘两个功率透过率不同。下层发光仅通过出射侧，按同一辐射亮度尺度转换一次。
背面/全反射是合法关闭路径，coverage 不随之变成洞；不能表示的数值映射返回 invalid。
共享底材在不同界面下不会复用错误的 view-dependent pre 或照明结果。

作者编译报告升至 version3，增加 canonical directional contexts、展开 response operations
和 terminal evaluations 三项结构计数，目标 profile 可独立限额。它们不等于 GPU 指令数、
实际活动瓣、寄存器、纹理查询或时间；这些无实测字段继续保留 unknown。代码/ABI布局不
因方向上下文增加 storage binding、MRT 或额外 pass；shader源码变化按现有精确源码身份
发布。普通单块材质仍使用原路径。

性能取舍：独立方向确实增加 pre、临时值与逐光源工作，不能以“纹理共享”称为零成本。
Metal 初轮将大型 BSDF 包在每 context 的条件分支内，暴露长时间冷编译；改为以合法
备用方向执行线性内核，再显式清零关闭路径的贡献，避免扩大大型控制流区域。关闭路径
仍可能执行 BSDF，实际 GPU 成本与寄存器压力须另测，不宣称预算通过。数值/冷编译经过
见核验 §8.55。

模型边界仍开放：这是同一点的平滑显式界面单次传输，不是粗糙角卷积、完整层间反弹、
介质体散射、横向位移或足印沿虚拟层厚度传播。复合 top 的完整角度传输算子仍不能由
标量 beam 与一个边界法线精确代表。终端 OpenPBR 使用各自局部介质参数，不暗中重写
其 IOR；绝对介质栈、双向/复杂透射事件和完整独立 layered PT 需要后续明确实现。
CPU同模型对照不代替独立PT整图，所有 L0–L3 与 AAA 预算要求继续有效。

#### 17.7.37 GI 次级边界的有界 VT 页需求（2026-12-03）

有实际纹理行的 Native GI 在同一次 covered BVH walk 中，给每条 ray 保留一个 raw12
material/UV/gradient 样本。候选来自已经合法求值的独立 coverage，包含 coverage=0 的
合法空洞；先选样再跳过空洞，不仅依赖最后提交的 hit。phase 的高低字与 ray/triangle
身份进入确定性 hash priority，同优先级按 triangle index 决定。不会扫描被 BVH 剪掉的
后景，不改变最终最近边界、无效材质阻挡、PDF 或透明覆盖估计器。

原 hit 仍是44 words，ray仍是28 words，材质/evaluator ABI10/4不变。raw12 是 live hit
前缀后的独立 ancillary tail：valid、material/generation/revision、UV、scalar、reserved0、
四个 UV 导数。只有显式反馈配置才声明/写入尾部；None仍只使用hit范围。所有边界记录
都在GPU求交后生成，没有host hit或page需求注入。miss/非法身份/unknown足印不沿用上一帧
样本；已知零导数保留合法point查询。covered counts扩为32B uniform，不增加storage binding。

高层通过 immutable material snapshot 的纹理行 high-water mark 区分实际纹理和dummy
binding；这不是活动引用数，退休洞仍可位于mark以内。小ray批次使用既有host output空余
容量，满65536ray时尾部最多额外3MiB；不另建sample buffer。slot/output沿已验证的COW
协议冻结，publication保留精确recorder/output/material/creator；记录标记还必须配合同帧
成功Native提交receipt，准备或单独record不能授权捕获。

Cleanup将GI作为额外逻辑输入，和camera、Masked共用原GPU页转换shader、4096记录预算、
两个pending ticket及同一working set。raw offset以word计，与Masked的sample offset不同。
CPU和GPU都证明offset恰为ray_count×canonical hit words，并验证完整尾部范围，不能把
看似合法的hit前缀当作反馈。GI允许canonical零足印，普通raster背景零足印仍拒绝。
material generation/revision、reserved、有限性、scalar/gradient一致性和作者sampler继续校验。

缓存只保存物理binding身份和范围，不持有GI frame或新增锁；每次构图直接保留当前已认证
publication，并声明compute-write→storage-read。readback copy后的callback和pending owner
继续保留它，取消、creator/device替换或ticket退出不能提前复用。原origin/源内容身份、
观测帧TTL和同帧聚合水位保持；GI没有独立调用set_feedback覆盖相机需求。错GI输入只撤销
该输入。新gi_submissions/gi_samples计数仅记录实际提交的选择，不把计划当作执行。

PrepareAssets的反馈poll处理完成票据后，撤下producer上一帧handoff，并对没有任何
recorder/graph/readback reader的slot释放当前VT lease。暖upload与bind-group配方保留，
下次准备重新取得精确lease；不能仅清理retired列表而把当前lease永远留在空闲slot中。
这使停止GI后的细页需求过期后，VT确实可以取得空闲slice并退回尾页。仍被reader保留的
slot不变，不以record、帧号或CPU对象退出代替GPU completion。

八维取舍：性能不新增BVH walk/storage binding/独立反馈池，但每有效候选增加hash/足印
处理、每ray最多48B GPU写入及转换dispatch；私有临时值可能增加寄存器压力，未测GPU预算。
效果覆盖冷空洞自启动和屏幕外边界，采样有界且不是全交点穷尽。易用性默认系统自动接入，
低层显式选择反馈。维护性复用既有footprint/page shader和调度器；扩展性保留独立typed
publication。迭代性迁移低层prepare调用，不保留旧签名。健壮性隔离错输入、清空旧样本，
保留completion/source拒绝语义。安全性无unsafe，exact creator/范围/快照贯穿实际copy。

实际GPU及默认App门禁见核验§8.56。完整semantic/材质矩阵、自动逐像素receiver、完整
normal-map/粗糙/介质多事件、所有外部producer生命周期、独立PT和跨设备生产预算仍开放；
此页需求生产链不等于完整GI/分层传输或全域全帧完成。

#### 17.7.38 OpenPBR 归约证明、编译接线与光学层栈作者工具（2026-12-24）

本节记录 L0–L3 收尾的四项交付，不把未完成项写成已完成。

**OpenPBR 等价归约**。`pkg/prism_render_material/src/reduction.rs` 新增
`reduce_to_openpbr(program, policy)`：单 OpenPBR 终端、ParameterBlend 恒等/冻结端点/
受信任参数域 blend、Mix 恒等/冻结端点、Coverage 冻结为 1.0 可证明为单块 OpenPBR；
任意 Layer 保守拒绝（L0 IR 不携带闭包参数值，无法证明单界面等价），双响应 Mix、
运行时权重、非冻结遮罩、非 OpenPBR 终端同样稳定拒绝并给出诊断码。证明哈希按规范化
内容计算，排除源节点 ID、归一化正负零。归约是显式 opt-in：
`MaterialArtifact::openpbr_reduction: Option<MaterialOpenPbrReduction>` 默认 `None`
保持历史行为。`ExistingTerminal` 将 `optical_program` 与 `record.optical_program`
置空，走 `SurfaceFastPath`，所有 `compile_runtime_response_with_*_resolver` 跳过
终端/方向 codegen，`publish_optical_program` 返回 `Ok(None)`。`FrozenParameterBlend`
仅在 artifact 无 texture 行且无 `procedural_source` 时烘焙；存在资源依赖保留
directional 程序并写 `openpbr_reduction.frozen_blend_requires_resources`。`RuntimeWeight`
与所有拒绝保留分层程序并写 `OpenPbrReductionRetained` 诊断，reason 携带稳定规则码与
节点。`compile_report` 对 admitted program 重算同一纯函数，保证 response/record/report
一致。限制：信任事实（规范 schema、blend contract、frozen inputs）由调用方显式提供；
资源依赖按 artifact 可见行保守判断；归约诊断不阻断 Admitted，由调用方决定路径。

**光学层栈作者工具**。`pkg/prism_render_material_authoring/src/layer_stack.rs` 新增
`LayerStack` 编辑 API：`LayerParameter` 含 7 个参数（`SurfaceSchema`、`SurfaceContentHash`、
`InterfaceEtaA`、`InterfaceEtaB`、`InterfaceRoughness`、`MediumAbsorption`、
`MediumThickness`），带单位、色域、范围与 dynamic/invalidation 元数据；`LayerSpec`/
`set_parameter` 校验 IOR>0、roughness 在 `[0,1]`、吸收≥0、厚度≥0 且有限。
`InterfaceRoughness`（MaterialX `interface_roughness`，float/Unitless/NonColor/`0..=1`）
在当日 L3 交付时为静态、影响置换的参数（`dynamic=false`、`affects_permutation=true`、
`STATIC_INVALIDATION`；已在 §17.7.39 的 L4 改为运行时动态，以下为历史记录）：roughness
烘焙进 `OpticalProgram` 哈希与生成 WGSL，没有运行时
覆盖名；XML 缺失时默认 `0.0` 兼容旧文档，越界或非有限值报 `InvalidValue`。
`LayerSpec::new` 签名不变。支持插入/删除/交换/移动层（索引 0 为最顶层）、设置 substrate、
校验层 identity（≤96 字节、ASCII 字母/数字/`_-.` 开头、禁止保留字 `substrate`），
失败不改状态。XML 采用 MaterialX 扩展 `<prism_layer_stack name graph version="1">` 与
`<prism_layer ...>`，`to_document_element`/`from_document_element`/`from_xml`/`to_xml`/
`apply_to_document` 往返保真并显式拒绝畸形文档。`preview(profile)` 复用
`OpticalGraphBuilder` 降级为 `OpticalProgram` 并调用 `compile_report`（version 3）：
roughness 为 `0` 时调用 `builder.interface` 保持光滑程序哈希与节点 ID 不变，`>0` 时调用
`builder.rough_interface` 写入接口粗糙度；给出 `LayerNodes`/`TerminalNodes`/`OpticalNodes`、
能力需求、schemas 与诊断；`blocking_diagnostics()` 过滤预期的 `MissingOpticalSource`，
策略 `KeepAuthored`/`RetainAndReject`/`OfferReplacement` 不自动替换资产。限制：预览以
`source: Ok(None)` 评估，decision 固定 `Incomplete`；未集成 UI/session 编辑界面，未发布
资产；`LayerNodeMap::dynamic_override_names()` 仅对四个动态参数（`eta_a`、`eta_b`、
`absorption`、`thickness`）生成 `optical:{node}:{suffix}`，roughness 不在其中。

**L2 粗糙界面传输与有界层间多次散射**。`pkg/prism_render_material/src/rough_transport.rs`
新增确定性 GGX 微表面工具：`ggx_alpha=roughness²`、GGX NDF、height-correlated Smith
`G2`、非偏振电介质 Fresnel；`scatter_interface` 按 `D(h)(n·h)` 对微表面法线重要性采样
（修复 `radical_inverse_2` 的 32 位反转，使 8 个方位角均匀覆盖），反射/透射原始权重为
`F·G2·(wi·h)/(mu·h.z)` 与 `(1−F)·G2·(wi·h)/(mu·h.z)`，再对有效样本归一化为 partition
of unity（作为单次散射几何遮挡损失的补偿），smooth 极限退化为解析 `F`/`1−F`。掠射微表面
法线钳制阈值由 `1e-4` 改为 `2e-3`（f32 下 `1−cos²` 舍入会把全反射误判带入 eta=1 路径），
CPU 与 WGSL 同步。`OpticalGraphBuilder::rough_interface(eta_a,eta_b,roughness)` 将接口
roughness 作为 side metadata 写入 `OpticalProgram` 并纳入哈希，
`OpticalProgram::interface_roughness` 读取；smooth 路径哈希与生成文本不变。
`directional_transport` 为粗糙接口展开 8 个等权 `1/8` GGX lobe，`TransportOp::Layer` 增加
`previous` 以跨分支累加，`TransportScope` 增加
`lobe_normal`/`lobe_weight`/`branch`/`branch_count`；CPU `CompiledLayeredResponse` 与
WGSL codegen 统一“每个分支只携带一次 lobe weight”：view 侧
`layer_so=weight*(beam*inv_eta_sq)`，light 侧 beam 累加乘以 `layer_bw`，CPU 的
`beam_in`/`beam_out`/`direct`/`transmission`/`emission` 同样乘一次权重，修复嵌套粗糙层
的 8 倍能量问题。生成的 WGSL 由 naga 30 做 parse+validate，覆盖 rough 高/低 eta 形态与
smooth 单分支形态。`evaluate_layer_stack` 保留为离线/物理参考求解器（16 方向网格、64
微表面样本、默认最大阶数 8 的 Neumann 级数），光滑平板多阶反射/透射与解析
`2R0/(1+R0)`、`(1−R0)/(1+R0)` 对照，随机粗糙多层白炉满足 `R+T+residual≤1+2e-3`。
限制：实时 GPU 路径仍是每个 scope 一次方向过界面加固定 8 个 lobe 的单次散射，未内联层间
高阶多次散射；8 个 lobe 等权 quadrature 不使用离线 `scatter_interface` 的 NDF/Smith
几何权重，且只经扰动法线的 Fresnel 透射项 `interface_beam` 进入下层，未逐 lobe 建立独立
微表面反射 BSDF 分支；naga 只验证 WGSL 语法/类型，不验证 GPU 运行期数值；界面按无损
电介质近似，吸收由层间 gap/介质项处理。

**验证**：`prism_render_material` lib 测试 1041 passed / 0 failed（含 5 项
`rough_transport`、含 naga 校验的 `directional_codegen` 12 passed / 0 failed）；
`prism_render_material` `--tests` 通过；`prism_render_shading` lib 3491 passed / 0 failed /
6 ignored（含 2 项真实 layered 路径粗糙白炉），`--tests` 通过；
`prism_render_material_authoring --all-targets` 120 passed / 0 failed（114 既有 + 4 项归约
接线 + 2 项 roughness 测试）。lead 复核重跑 material `rough_transport` 5/0、
`directional_codegen` 12/0、shading 粗糙白炉 2 项、authoring `layer_stack` 14/0；专用
target 已清理。仍开放：实时 GPU 层间多次散射、逐 lobe 物理权重与动态粗糙度覆盖、绝对
介质栈、独立 layered PT 整图、作者 UI/session 集成等，见 §17.8 与任务树。

#### 17.7.39 L4：运行时接口粗糙度、有界分支预算、会话层栈编辑与层栈制品发布（2026-12-24）

本节记录 L4 四项交付。§17.7.38 中接口粗糙度是静态参数、不存在运行时覆盖名的限制由本节取代。

**运行时动态接口粗糙度**。`DirectionalInputValue::Interface` 增加 `roughness: f32`，
`words() = [eta_a, eta_b, roughness, 0]`，`validate()` 校验其有限且在 `0..=1`。
`OpticalProgram::interface_roughness` 映射的存在表示接口是 rough-capable、值只是默认
roughness；`OpticalGraphBuilder::rough_interface` 即使 roughness 为 0 也写入映射，使拓扑
能力与默认值解耦，`interface()` 保持原 smooth 路径；`OpticalGraph::from_program` 重建
图时保留映射。`DirectionalInputSlot` 增加 `rough_capable`，`bound_topology_words` 对
rough-capable Interface 使用 tag `11`、smooth 保持 `2`；smooth 接口仍拒绝非零 roughness
（绑定 word2/word3 必须为 0）。layout 继续按精确 `OpticalProgram` hash 匹配，修改默认
roughness 触发重编，运行时实例覆盖不重编。实例 schema 为 rough-capable 接口额外暴露
`optical:{node}:roughness`（`OpticalInput(index, 2)`，Scalar/Unitless/`0..=1`，动态、
`affects_permutation=false`、invalidation 为 `PARAMETERS|SHADING_CACHE|TEMPORAL_HISTORY`）；
smooth 接口不暴露，lane 2 仍报 `SchemaMismatch`。作者工具 `InterfaceRoughness` 同步改为
`dynamic=true`、`affects_permutation=false`、`DYNAMIC_INVALIDATION`，`LayerOverrideNames`
增加 `roughness`，`dynamic_override_names()` 返回 `eta_a`/`eta_b`/`roughness`/`absorption`/
`thickness` 五个名字；`lower()` 始终调用 `builder.rough_interface`，层栈所有接口默认
rough-capable。

**有界分支预算与 CPU/WGSL 同步**。`DirectionalTransportPlan` 增加
`interface_lobes` 并设置硬预算 `MAX_EXPANDED_SCOPES = 20`、`MAX_LEAF_BRANCHES = 8`，
避免嵌套 rough 层按 8^深度 静态展开撞上 64 KiB 源码上限。分配由程序结构确定性决定：
rough 接口从 1 lobe 开始，按“从根出发的层深度 + node id”顺序、外层优先逐次倍增到
2/4/8，同时满足 scope 与叶路径乘积预算；当前典型分配为单 rough `[8]`（9 scopes）、
两层 `[4,2]`（13）、三层 `[2,2,2]`（15）、四层链 `[2,2,1,2]`（19）。1 lobe 接口走
宏观法线单分支，2/4/8 使用同一 Hammersley 序列
`ggx_lobe_sampling(index, count)`（`u1=(index+0.5)/count`，`u2=bit_reverse(index)`，
方位对称），权重 `1/count`，每个 parent scope 的分支权重和为 1。运行时 roughness 只
缩放 GGX `alpha`、不改变采样坐标与分配。CPU `CompiledLayeredResponse` 与 WGSL codegen
共用 `ggx_lobe_normal(roughness, branch, branch_count)`；`roughness <= 1e-6` 或
`branch_count <= 1` 使用宏观法线，r=0 与 smooth 语义一致；扰动法线的 facing 修正与权重
各只应用一次，view/light 两侧对称。WGSL 把每层切线框架与 GGX alpha 提升到 scope 外，
消除重复计算。生成的 bound directional WGSL 经 naga 30 parse+validate，覆盖 rough 默认
0/1e-8/0.9/1.0、高/低 eta 与 2/3 层嵌套，三层 bound body 为 52,045 bytes（低于 64 KiB，
约 12 KiB 余量）。

限制：2/4/8 等权 lobe 是 GGX 积分的确定性 quadrature，不是 `scatter_interface` 的 NDF/
Smith 重要性采样；2/4 瓣在嵌套层下较粗，预算受限被分配为 1 瓣的接口直接使用宏观法线、
不体现运行时粗糙度；分支展开仍是静态直线 WGSL 而非循环，运行时评估次数随层数近似
乘积增长（线性层栈约 1–2 天可改为循环生成，任意 DAG 约 3–5 天且需同步 CPU 语义）；
离线 `evaluate_layer_stack` 仍固定 8 瓣；本轮未运行 GPU 运行期数值或性能测试，naga 只
校验 WGSL 语法/类型。

**作者会话层栈编辑**。`session.rs` 增加 `LayerStackEdit`（`SetSubstrate`、`InsertLayer`、
`RemoveLayer`、`SwapLayers`、`MoveLayer`、`SetParameter`，含 `insert_top`/`remove` 便捷
构造）、`AuthoringEdit::LayerStack` 与 `AuthoringEditError::LayerStack(LayerStackError)`；
`AuthoringSession` 增加 `layer_stack()` 与 `apply_layer_stack(edit)`，复用统一 apply/undo/
redo 历史。实现先在克隆文档上执行 `LayerStack::from_document` → mutator → validate →
`apply_to_document`，任一步失败均不改变 document/revision/undo/redo；无变化的移动不增加
revision。`tests/layer_stack_session.rs` 5 项测试覆盖六类编辑、参数/基底、undo/redo、18 个
失败场景与普通 `AuthoringEdit` 交替。

**层栈到 MaterialArtifact 发布**。`MaterialArtifactRequest` 增加
`layer_stack: Option<(LayerStack, CompileReportProfile)>` 及 `with_layer_stack`/
`with_layer_stack_from_document`，`MaterialArtifact` 增加 `layer_stack: Option<LayerStackPreview>`。
build 时校验层栈并 `preview`，要求存在程序且策略为 `KeepAuthored`；OpenPBR 归约不作用于
层栈程序；procedural graph 自带 optical program 且层栈也发布程序时报
`ConflictingOpticalPrograms`。`compile_report` 的 Artifact 输入在层栈程序存在时以它作为
唯一光学程序来源、跳过 procedural graph 的 OpenPBR reduction 诊断，`check_snapshot` 以
层栈程序为 expected、允许无程序 procedural 图共存并检测双程序冲突。
`tests/layer_stack_artifact.rs` 共 11 项（7 项发布 + 4 项报告）。
限制：`LayerStack::preview` 仍以无限诊断预算 lower 后仅按 profile 检查报告、不生成 bound
WGSL，因此 profile 通过不保证 bound directional 编译成功（真实编译仍需调用
`compile_bound_directional_response_body`）；UI 尚未接入。

**验证**（详见 verification §8.58）：`prism_render_material` lib 1045 + 集成 94 =
**1139 passed / 0 failed**；`prism_render_material_authoring --all-targets`
**137 passed / 0 failed**（含 `layer_stack` 15、`layer_stack_artifact` 11、
`layer_stack_session` 5）；`prism_render_shading` lib 3492 + 集成 34，6 ignored / 0 failed；
`cargo check -p prism_render_app --tests` 通过。lead 复核重跑 material 1139/0、authoring
137/0、shading 4 项 rough 测试及嵌套 rough 白炉 1/0；专用 target 已清理。仍开放：循环式
transport codegen 消除 8^N 静态展开与预算降质、实时 GPU 层间多次散射与逐 lobe 物理权重、
绝对介质栈、独立 layered PT 整图、作者 UI 集成、跨后端 GPU 数值/性能门禁。

#### 17.7.40 L5：循环式传输生成与分层参考整图对拍（2026-12-24）

**目标与范围**：消除 L4 线性 rough 层栈的 8^N 静态 WGSL 展开与分支预算降质，并用
独立 layered PT oracle 对实时 CPU 分层响应做整图级对拍，定量归因实时近似的缺口。

**循环式传输生成**：
- `directional_transport.rs` 新增 `LinearLayerStack` 与 `linear_layer_stack(program)`，
  仅识别根到基底的纯 `Layer` 链（每层 top 为 SurfaceClosure/ParameterBlend 终端、
  interface 为 Interface、medium 为 Medium，bottom 为下一 Layer 或终端基底；
  Mix/Coverage/非终端返回 None）。线性栈且至少一个 rough-capable 接口时，每个接口
  分配完整 `ROUGH_LOBE_COUNT=8` 瓣并直接走 `compile_with_lobes`（不受
  `MAX_EXPANDED_SCOPES=20`/`MAX_LEAF_BRANCHES=8` 限制）；通用 DAG 仍走原
  round-robin 有界静态回退。
- `directional_codegen/transport.rs` 新增 `emit_linear_transport`：预烘
  `ggx_lobe_sampling(i,8)` 的 u1/cos/sin `array<f32,8>`，每层预计算切线框架/
  `layer_ma=max(r²,1e-4)`/`layer_md=ma²-1`/`layer_bw=0.125`。view-only 侧每层一个
  `for(layer_b{k}<count)`，逆序闭合累加 `cx=co*so` 与 ce/co；light 侧每光源内每层一个
  `layer_lb{k}` 循环，以同一分支索引在两侧计算扰动/facing 法线并调用
  `prism_layer_map_interface`，rough 权重只进入出射/往返/`beam_in`，light entry 不加权。
  `r<=1e-6` 走宏观法线、`r=0` 不做 facing；smooth 层 count=1 且不加权；`check()` 仍
  64 KiB 硬上限。只有光滑线性层栈保持旧静态文本。
- naga 30 parse+validate 覆盖 2/3/4 层、rough defaults 0/1e-8/0.9/1.0、高/低 eta；
  bound body 体积 21,471/29,718/37,958 bytes（线性增长，旧 8^depth 不再出现）。CPU
  `DirectionalTransportPlan` 线性栈 scopes 2/3/4 层为 73/585/4681，6 层在默认
  64*1024 评估预算触发 `SourceTooLarge`。
- 限制：WGSL 体积仍随层数线性增加（约 8 KiB/层）；CPU 仍按 GGX 路径展开（受评估预算
  限制）；通用 DAG 仍为有界静态回退且 lobe 数为 1/2/4/8；本轮只有 naga/字符串/CPU
  测试，尚无 GPU 数值回读对拍（转入 L6）。

**分层参考与整图对拍**：
- 参考侧修复 `reference_pt/rough_dielectric.rs` 的 `RoughDielectric::sample` 出射侧
  eta/Fresnel：`cos_o = n·wo`，`eta = if cos_o>0 {ior} else {1/ior}` 用于
  `fr_dielectric`/`refract_through`；修复前 sample 0.14494 vs evaluate 0.27085，修复后
  0.35797 vs 0.35518。`text/unit/reference_layered_path.rs:196-198` 的 max_draws 由 4
  改为 1，使 draw 预算测试确定性触发 `DrawBudgetExceeded`。
- 新增 `pkg/prism_render_architecture/tests/layered_path_reference.rs`（9 tests）：
  smooth slab 解析多重反射（ior 1.2/1.5/2.0、含吸收，rel 0.06%-0.69%）、smooth 白炉
  1.00000、rough 白炉 0.755、evaluate 能量/互易、rough_dielectric 上下两侧
  sample/evaluate/pdf 与 multiscatter 一致。
- 新增 `pkg/prism_render_shading/tests/layered_pt_parity.rs`（9 tests，8×8 方向网格=64
  像素、15 材质栈、固定种子）：lambert rel_rms 0.0005；metal r0.4/0.8 rel_rms
  0.022/0.0057；smooth 单 pass 与完整 PT 的比值逐通道等于解析内部反射级数 `1-ρE`
  （thin 0.6428 vs 0.6421，thick 吸收比值 [0.9249,0.8455,0.7461] vs
  [0.9245,0.8449,0.7454]）；TIR 临界角以上双方为 0。
- 实测缺口（只报告未改实时源码）：rough 能量比 realtime/reference-sample =
  0.347/0.456/0.578（r=0.1/0.4/0.8），多层 0.68-0.72，over metal 0.28-0.55；实时互易
  不对称 smooth 0.000000、rough 0.016-0.80（`facing_interface_normal` 独立倾斜两侧）。
  根因：缺粗糙接口反射 lobe、层间高阶多次散射、8 个等权 lobe 无 NDF/Smith 权重、
  facing 破坏互易。
- 参考侧遗留（转 L6）：`ggx_energy.rs` alpha 轴向 LUT 把 alpha=0.01 夹到 0.03125 导致
  低粗糙度 `1-E_avg` 高估约 5-6×；`rough_dielectric_aniso.rs` 出射侧同样存在
  eta/Fresnel 方向 bug。参考 `LayeredPath::evaluate` 对 r=0.1 窄粗糙 connector 重尾
  高方差（单像素 2M walks 批均值 0.038-0.313），本次 rough 栈用 sample-based 能量断言。
- 验证：`layered_path_reference` 9 passed/0（2.22s）、`layered_pt_parity` 9 passed/0
  （13.62s）；L5 循环代码生成后 material 1140 passed/0、shading lib 3492+集成 34
  （6 ignored）/0、authoring 137/0。

#### 17.7.41 L6：参考 PT 能量与各向异性方向保真、GPU 粗糙层栈数值对拍（2026-12-24）

**参考侧能量表修复**：`pkg/prism_render_architecture/src/reference_pt/ggx_energy.rs`
- `ALPHA_NODES`（:56）由夹到 0.03125 的表改为 16 个非均匀节点
  `[0.0, 0.001, 0.0025, 0.0045, 0.009, 0.019, 0.042, 0.095, 0.16, 0.245, 0.43, 0.57,
  0.69, 0.8, 0.955, 1.0]`，row 0 为解析 `E=1`；`alpha_weights`（:91）在 alpha 轴做
  clamp + 确定性二分（≤4 次比较、无超越函数），cos 轴保留均匀中轴权重；
  `directional_albedo`/`average_albedo` 签名不变。
- 重烘 `ALBEDO_DATA` 与 `AVG_ALBEDO_DATA`（avg 用 64 个 cos 中点 × 2^15 样本，行用
  2^16 样本）；`multiscatter_lobe` 分母阈值由 `1.0e-4` 收紧到 `1.0e-7`（:141），解除
  低粗糙度补偿被截断的问题。
- 低 alpha `1-E_avg` 旧值：alpha≤0.03125 全为 0.00392；MC 真值 8e-6（0.001）、
  1.47e-4（0.005）、5.13e-4（0.01），即高估 490×/26.7×/7.64×。新表插值：0.001→6.0e-6、
  0.005→1.58e-4、0.01→5.40e-4、0.03125→4.21e-3、0.1→2.83e-2、0.5→2.99e-1、
  1.0→5.91e-1；alpha=0.001 的相对误差仍约 25%（deficit 仅 ~1e-5，绝对误差 ~2e-6）。
- `lut_matches_monte_carlo`（:256）现断言方向 drift<5e-3、avg drift<2e-3（节点处），
  并显式覆盖 alpha 0.001/0.005/0.01/0.03125/0.1/0.5/1.0：`|baked_deficit - mc_deficit|
  <= 3e-5 + 0.15*mc_deficit`，cos=0.5 方向 drift<5e-3。

**各向异性 rough dielectric 出射侧修复**：
`pkg/prism_render_architecture/src/reference_pt/rough_dielectric_aniso.rs` 的
`AnisoRoughDielectric::sample`（:295-325）
- 帧固定为 `normal`（不再 `faced_toward(wo)`），拒绝 `|cos_o| < COS_EPS`；在观察半球
  镜像采样（`wo_faced` 用 `sign*cos_o`），采样半程向量再镜像回原半球；`eta = ior`（cos_o>0）
  或 `1/ior`（cos_o<0）；`fr_dielectric(wo·wm, eta)`，反射/透射都用镜像半程向量，D/VNDF
  用 `wm_up = wm.faced_toward(+z)`（两者都是法线符号偶函数）；`refract_through(..., eta)`。
- `evaluate`/`pdf` 未改（`etap` 与内部 `fr_dielectric` 符号翻转已正确处理出射侧）。测试
  `sample_is_consistent_with_evaluate_and_pdf`（:450）覆盖 wo 上下两侧各 30k 样本（每侧
  >1000 样本经检），新增 `reflection_is_reciprocal`（:499）、
  `microfacet_masking_never_adds_energy`（:549）补充 below-side 无损上界
  `R+(1-R)*ior^2`。

**GPU 粗糙层栈数值对拍**：只改测试文件
`pkg/prism_render_app/text/unit/lighting_gpu_directional.rs:1044-2021`（+960 行），未改
生产物理实现。
- 新增 3 个 GPU 测试（真实硬件 Apple M2 / Metal 4）：
  `physical_gpu_rough_linear_stack_matches_cpu_across_roughness_and_ior`（:1453，11 cases：
  2 层 r=0/0.1/0.4/0.8、低/高 eta、tilted transmit/TIR/掠射、3 层，max_abs=0.000207
  max_rel=0.000775）；`physical_gpu_rough_roughness_updates_at_runtime_without_rebuilding_the_pipeline`
  （:1592，6 runtime lane2 cases，max_abs=0.000191 max_rel=0.000778，非法 r>1 清除、smooth
  lane2 拒绝/清除通过）；`physical_gpu_rough_linear_stack_energy_and_weight_semantics`
  （:1773，max_abs=0.000779 max_rel=0.000611；lossless 2-layer direct=
  [1.2732396,0.6366198,0.3183099] vs L/π，top_only 同值）。
- 全量 filter `directional_layered_tests` 16 passed/0 failed（9 个 lighting_gpu directional
  + 7 个 lighting_trace_gpu hardware），270.57s；lead 复跑 `physical_gpu_rough_` 3 passed/
  0 failed（127.76s）。
- TIR 残留说明：2.1759e-4 不是接口透射或 rough 多瓣泄漏，而是 top 黑 surface 自身的
  Kulla-Conty multiscatter 补偿 floor（`multiscatter_direct_parts` 用 `f_avg(f0)`，f0=0
  时 floor 为 1/21）；同几何 1-layer top-only 与 smooth 接口 TIR 的 direct 均为
  [0.0002175916,...]，GPU/CPU 差 <1e-7。断言为 GPU≈CPU（abs<1e-5）、TIR direct<1e-3
  （能量上界）、transmission/emission<1e-5、与 top-only/smooth TIR 相等；另加
  specular_roughness=0 的严格关闭子用例（direct=2.1602209e-7 <1e-5）。

**验证**：`reference_pt::` 316 passed/0（含 ggx_energy 3/0、rough_dielectric_aniso 7/0）、
`layered_path_reference` 9/0；lead 复跑 `layered_pt_parity` 9/0（13.37s）。全 architecture
lib 11873 passed/9 failed 均为修改范围外（8 个 lighting/contract + 1 个 particle/compiler
naga SampleDepth，来自工作区他人改动）。**仍未解决（沿用 L5 发现）**：实时侧缺粗糙接口
反射 lobe、层间多次散射、NDF/Smith 逐 lobe 权重，facing 破坏互易；绝对介质栈、作者 UI、
跨后端性能门禁、完整材质矩阵未做。实现预算与 GPU 数值已按 Apple M2 实测，其他后端
未验证。

#### 17.7.42 L7：实时分层界面反射与互易、有界多次散射、层栈作者工作台（2026-12-25）

**定位**：把 L5/L6 已发现的实时侧物理缺口（缺粗糙界面反射、facing 逐方向倾斜破坏互易、
缺层间多次反射、逐瓣 NDF/Smith 权重未落实）做第一轮物理收口；并为作者侧提供真实编译
预览与无头工作台。仍是实时有界近似：粗糙反射采用宏法线连续 GGX/Fresnel 瓣 + 8 个扰动
法线透射分支，不是完整 GGX VNDF 随机游走；方向形状残差保留并如实记录。

##### 17.7.42.1 实时分层物理（l7-interface-physics）

改动集中在 `pkg/prism_render_shading/src/layered.rs` 与 `pkg/prism_render_material/src/`
`directional_transport.rs`、`directional_codegen/transport.rs`；`reference_pt` 与
`native_layered_primitives.wgsl` 未改。

- **界面反射**：每个 Layer 的粗糙界面在 `direct` 中加入一次连续反射瓣（仅
  `previous==None && branch==0`），`f = D_GGX(n·h,r)·G2(cos_v,cos_l,r)·F(v·h,η_b/η_a)·cos_l / (4·cos_l·cos_v)`，
  乘 `beam_in·beam_out·illuminance·visibility`，带 view/light/geometry facing、有限性、
  非负检查；不乘 branch 权重，`r=0` 保持 smooth delta 语义（连续求值仅透射）。smooth
  与 rough-capable r=0 的程序等价测试通过。TIR 下透射关闭；反射路径受上述守卫约束。
- **互易**：删除 `facing_interface_normal` 逐方向独立倾斜；view/light 共用同一扰动微法线
  `perturb_normal(macro, ggx_lobe_normal(r, branch, count))`（`r<=1e-6` 用宏法线）；入射侧
  角通量比改为宏法线投影对称式 `dot(parent.light,macro).min(1)/dot(refracted,macro).max(1e-4)`。
  所有测试栈（rough 0.1–0.8、嵌套、TIR）swap(view,light) 互易 max_rel_asymmetry=0.000000。
- **分支权重**：view 侧 `exit=weight·beam·inverse_eta_sq`、light 侧 `entry` 不再含 weight；
  weight 只在 round-trip/beam 聚合处乘一次（嵌套 rough 不再 ×8）。
- **有界多次散射**：每层用解析内部返回积分
  `E(η,σ,d)=∫₀¹ R_in(c)·exp(-2σd/c)·2c dc`（`c_crit` 分段、TIR 段 `c²` 与非 TIR 段
  `(1-lower)/η²` 变量替换，各 8 点中点，CPU/WGSL 同式），几何级数增益
  `gain=1/max(1-bottom_albedo·clamp(E,0,0.999),1e-3)` 仅作用于 direct/transmission，不作用于
  emission/beam/coverage；粗糙 round-trip 另乘对称 Smith G2；albedo 链为
  `Terminal=clamp(base_color·clamp(base_weight))`、`Layer=clamp01(1-R_normal+T_rad·bottom_albedo·gain)`。
- **代码生成**：线性 rough 栈保持运行时嵌套循环（8 瓣、8+8 积分常量循环、无新 shader
  helper）；通用 DAG 静态回退实现同一 albedo/gain/G2/反射流程，新增 18 节点静态预算
  `MAX_STATIC_EXPANDED_NODES`，超预算时按外向内 8→4→2→1 确定性缩减 interface 瓣数；
  线性栈不受该预算影响（2/3/4 层 scopes 仍 73/585/4681）。4 层 bound body 约 50,117 B
  （<56 KiB 测试阈值、<64 KiB 硬上限）。naga 30 parse+validate 覆盖 rough 默认 0/1e-8/0.9/1.0、
  高低 eta、2/3/4 层及非线性回退。
- **实时 vs PT 残差（如实记录）**：smooth 薄板/白炉/厚吸收与解析级数/PT 比值约 0.998/
  0.994/1.000–1.002；rough/multi 能量比 rt/ref_sample_grid：rough_0.1 0.277/0.513=0.539、
  rough_0.4 0.316/0.411=0.769、rough_0.8 0.188/0.260=0.721、smooth_then_rough 0.294/0.268=1.095、
  three_layer 0.316/0.247=1.280；smooth_over_metal 0.908/0.787/0.672、rough_over_metal
  0.692/0.617/0.573。方向形状残差仍大：rough_0.1 rel_rms 20.8（max_abs 1.606）、rough_0.4
  0.452/0.0837、rough_0.8 0.514/0.0688，原因是以宏法线反射瓣+8 扰动法线近似完整 GGX VNDF
  路径。逐瓣 NDF/Smith 权重做到的是 round-trip G2 与分支预算，未实现完整逐瓣权重。

**验证**：material lib 1047 passed/0（含 directional_codegen naga 19 项）；shading layered
38 passed/0、`layered_pt_parity` 9/0（12s）；lead 复跑 material 1047/0、layered filter 28/0、
parity 9/0；GPU（Apple M2/Metal 4）`physical_gpu_rough_*` 3/0（lead 复跑 125.86s；11 用例
max_abs 0.002241/max_rel 0.000752、能量权重 max_abs 0.000779、运行时粗糙度 6 用例 max_abs
0.005847/max_rel 0.000617；HDR 比较容差改为 max(0.004,0.001·|target|) 因半浮点峰值，响应通道
容差未放宽）。完整 shading lib 3494 passed/1 failed/6 ignored，唯一失败为无关的
`reference_pt_adapter::tests::openpbr_cpu_golden_matrix_is_distinct_from_clearcoat_fixture`
（diff 4.2e-6 > 3e-6，文件未改动）。authoring 144 测试通过（见 17.7.42.2）。

**限制**：粗糙反射为宏法线连续 GGX 瓣而非 VNDF 多次弹射；方向残差大（见上）；非线性 DAG
18 节点预算使外层瓣可降至 4/2/1（线性栈保持 8 瓣）；8+8 中点积分在临界角高 eta 附近误差
约 0.006；albedo 为单次散射截断代理（忽略底层粗糙反射 albedo）；GPU 仅 Metal；未见
跨后端性能 P50/P95/P99。

##### 17.7.42.2 层栈作者工作台与真实编译预览（l7-authoring-workbench）

仅改 `pkg/prism_render_material_authoring`：

- `LayerStack::preview`/`preview_with_replacement` 现真实执行生产同款
  `DirectionalParameterLayout::compile` → `compile_bound_directional_response_body` →
  `compile_bound_directional_coverage_body`，通过新增 `CompileReportInput::OpticalSources`
  把真实 layout/response/coverage 采集进 report；成功时 `OpticalSourceBytes`/
  `OpticalCoverageSourceBytes`/`RuntimeOpticalParameterWords` 为 Known，失败时为
  `CodegenRejected` + Unknown(CompilationFailed) 且 blocking。版本化诊断
  `LAYER_STACK_SOURCE_DIAGNOSTIC_VERSION=1`，含 `LayerStackSourceStage::{ParameterLayout,
  ResponseBody,CoverageBody}` 与 `LayerStackSourceDiagnosticCode::{SourceTooLarge,
  UnsupportedOperation,InvalidPayload,CodegenFailed}`；`LayerStackPreview` 新增
  `parameter_layout`、`response_source`、`coverage_source`、`source_diagnostic`。64 KiB /
  16_384 word 上限未放宽。**契约变化**：preview 现在强制要求
  `CompileCapability::RuntimeOpticalParameters`（与生产 bound resolver 一致），无该能力
  profile 变为 Rejected(MissingCapability) 而非误报 Incomplete；已更新所有调用点/测试。
- 新增 `src/layer_stack_workbench.rs`（540 行，无 UI 依赖）与测试 951 行/6 项：
  `LayerStackWorkbench::{from_layer_stack,open_materialx,from_document,from_session,session,
  into_session,document,export,xml,layer_stack,revision,is_dirty,mark_clean,selected_layer,
  select_layer,clear_selection,apply_edit,insert_layer,insert_top,insert_bottom,remove_layer,
  move_layer,swap_layers,set_parameter,set_substrate,undo,redo,preview,preview_with_replacement,
  view,view_with_replacement}`；视图 `LayerStackWorkbenchView`（version/name/graph/revision/
  dirty/selected_layer/substrate/layer_count/layers/preview）、`LayerStackWorkbenchLayer`
  （top→bottom 行：surface、interface_eta_a/b/roughness、medium_absorption/thickness、
  7 个参数的 descriptor/value/override_name、dynamic_override_names）、
  `LayerStackWorkbenchPreview`（decision/strategy/admitted/blocking/incomplete/costs/budgets/
  source_blocker，`is_blocked()`）。全部编辑经 `AuthoringSession::apply_layer_stack`
  事务提交，失败不改 doc/revision/undo/redo/selection；静态参数 override_name 为 None，
  lowering 未产节点时整层 latent 名称 None。
- **验证**：`cargo test --offline -p prism_render_material_authoring --all-targets` 144 passed/
  0 failed（20+2+17+12+16+11+5+6+33+4+11+7）；lead 复跑 exit 0；`cargo check -p prism_render_app
  --tests` exit 0。遗留：`observed_bytes` 恒 None（codegen 未暴露）；ParameterLayout 阶段
  `limit_bytes` 为 None；预览源码丢弃不缓存，workbench 不提供源码获取 API。

本轮完成时 `/private/tmp/prism-l7-physics-target` 约 1.6 GiB（lead 清理）；仅 Metal
实测；未做编辑器 UI 实际接入（编辑器层尚无材质/层栈入口），未做跨后端性能/外部介质栈；
goal 继续保留。

#### 17.7.43 L8：逐瓣 VNDF 分层传输、角分布多次散射与半球通量反照率（2026-12-25）

##### 17.7.43.1 CPU 侧物理升级（layered.rs）

- 透射分支改为逐瓣 VNDF 权重：8 个 NDF 分位半向量 `h_i = ggx_lobe_normal(r,i,8)`，
  view 侧 `(1-F)·G2·(x·h)/(cos_x·cos_nh)·att / η²`，light 侧同式乘以
  `cos_l / cos_t_l`，`round_trip = entry·exit·(1/8)·gain`；旧 `geometry = smith_g2`
  不再重复进 `round_trip`，G2 进入分支权重（`interface_branch_weight`）。`η==1` 为
  全透射 identity（仅保留衰减），高粗糙走 `rough_internal_reflectance` 的 16 余弦节点
  ×8 NDF 分支积分；`interface_reflection_response`（宏法线解析 GGX/Fresnel 反射瓣）
  保持每界面 branch 0 只加一次。
- 新 `LayerOptics`：`return_factor`（E）、`escape`（内部单向透射逃逸通量）、
  `diffuse_reflectance = clamp(1-η²(1-E0),0,1)`、16 节点内部返回 `profile`、
  按底部粗糙度预计算的 `lobe_return`。`LobeDescriptor{specular,roughness}` 描述子树
  （Terminal=metallic/perceptual_roughness，Mix 线性插值，Coverage/Layer 透传），
  `ScopeLobe{bottom,view_lobe}` 在 prepare 阶段计算。
- 多层多次散射的 light 侧有效返回为
  `effective = mix(return_factor, min(view_lobe, light_lobe), specular)`，其中
  `view_lobe`/`light_lobe` 来自 `lobe_return`（8 分位×8 方位 = 64 cell 平均），
  `gain = 1/max(1-clamp(albedo)·clamp(E,0,0.999),1e-3)`；albedo 改用半球通量平衡
  `clamp(diffuse_reflectance + η²·escape²·bottom_albedo·gain_rf, 0, 1)`（lossless
  Lambertian 下精确为 1），取代原正入射代理。
- 修复 parity fixture 层序反转缺陷：`compile_realtime` 将 `spec.layers` 的反序
  对齐到参考 top/bottom；此前 L5/L7 的多层实时对拍数字受此影响（见 17.7.43.3
  勘误），单层结果不受影响。

##### 17.7.43.2 WGSL 同步与共享 helper

- `pkg/prism_render_material/src/directional_codegen/transport.rs`（+445）把新 CPU
  物理同步到静态回退与线性循环两种 emitter：32 次循环（16 余弦积分点含
  TIR/非 TIR 分段 + 16 profile 节点、rough 内部 8 GGX 采样）、16 节点 lobe 表、
  descriptors、`prism_layer_branch_weight`/`prism_layer_lobe_return` 调用、view 侧
  权重只乘一次（`layer_bw=0.125`）、light 侧不乘、旧 `layer_gs` 不入
  `round_trip`、保留连续反射瓣。
- 为把 4 层源码控制在 64 KiB 内，向
  `pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl`（+113）新增
  `prism_layer_branch_weight`、`prism_layer_lobe_table`、`prism_layer_lobe_return`
  三个 WGSL helper（与 CPU 同式、带对称性/η==1/guards/finite 注释），并在 material
  `directional_codegen/tests.rs` 的 `LAYER_TEST_PREAMBLE` 加严格同签名 stub 与测试
  断言。源码字节（compact body）：2 层 rough 31,819、3 层 43,095、4 层 54,364、
  static Mix 两层 rough fallback 34,643，均 <56 KiB（硬上限 64 KiB 未改）。

##### 17.7.43.3 验证、勘误与限制

- 验证（lead 复跑）：material `--lib` 1047/0（`directional_codegen` 20/0）、
  `--test layered_pt_parity` 10/10、shading `layered::tests` 28/0、authoring
  `--all-targets` 154/0；GPU Apple M2/Metal 4：agent 16/16（224.58s）、lead
  `physical_gpu_rough_*` 3/0（124.36s，max_abs 0.005597/0.003455/0.000779）。
  对拍（64×64 fine 能量比）：rough_0.1 0.998、rough_0.4 0.982、rough_0.8 0.992、
  smooth_then_rough 1.066、three_layer 1.151、smooth_over_metal [1.081,1.106,1.060]、
  rough_over_metal [0.854,0.900,0.923]；白炉 rough 0.9956/0.9871/1.0250；
  互易残差 ≤1e-6；点态方向 rough_0.1 rel_rms 20.9（窄瓣在 8×8 网格上的采样假象与
  近似共同作用）、rough_0.4 0.539、rough_0.8 0.851。
- **勘误**：§8.59.2/§8.60/§8.61 中多层（two/three_layer、smooth_then_rough、
  smooth_over_metal、rough_over_metal）实时对拍数字使用层序反转的 fixture，已被
  §8.62 重测取代；单层数字、参考侧修复与作者工具结论不受影响。
- 限制：非线性 DAG 的 rough static fallback 只有 naga/结构断言，无 GPU 数值
  parity；albedo 是半球通量平衡近似（对 Lambertian 精确，对非 Lambertian 基底为
  近似）；粗糙透射仍是 8 分位半向量近似，不是完整 VNDF 随机游走多次弹射；仅 Metal
  实测；`evaluate_layer_stack` 仍为离线参考。

#### 17.7.44 L9：作者闭环与非线性静态回退门禁（2026-12-25）

L9 在 L7/L8 的实时分层物理与作者工作台基础上补齐两条工程闭环。

**17.7.44.1 作者闭环**

- `layer_stack_validation.rs`：`LayerStackValidationOptions` 新增 `time_budget: Option<Duration>`，
  以及 `bounded()`（4×4 方向网格、4 batches、64 energy samples、1024 events/roulette、128
  evaluation walks、1_000_000 draws）与 `bounded_within(Duration)`。时间预算只在方向性
  检查和参考检查两个阶段边界检查，超时追加 `time_budget_exhausted` issue 并把剩余检查标为
  skipped；不设时间预算时结果逐位确定。
- `layer_stack_workbench.rs`：新增 `LayerStackWorkbenchValidationError`、
  `apply_edits`（先在克隆上回放全部编辑，全部成功才提交，原子）、`save`/`save_xml`（导出后
  标记 clean revision）、`validate`/`validate_bounded`/`validate_bounded_within`（不修改
  stack/document/revision/history/selection）。
- 编辑器 `material_panel.rs`：每层 7 个参数与 substrate 均可经 Commit 编辑（非法值只置
  state error、不改文档/历史）；工具栏新增 `material:save`、`material:save-xml`、
  `material:validate`；验证结果显式缓存，编辑后标 stale，下一次显式 Validate 才刷新；
  `build()` 只渲染缓存状态，不做重计算、不 panic。默认 options 为 `bounded_within(5s)`，
  provider 缺省为 None（验证结果为 Incomplete）。

**17.7.44.2 非线性 DAG 静态回退修复与预算门禁**

- 修复 `directional_codegen/transport.rs` 静态回退中 rough-capable 接口被分配
  `branch_count == 1`（宏法线单瓣）时的两个问题：branch weight 之前传入字面 `0.0` 粗糙度
  （CPU 用实际 roughness 计算 Smith G2），且漏掉了连续 GGX 反射瓣。现按
  `program.is_rough_capable(interface)` 使用运行时 `layer_rough{j}` 与反射瓣，
  `layer_bw` 的 beam 权重仍只在 `branch_count > 1` 时应用。
- `directional_transport.rs`：公开 `MAX_STATIC_EXPANDED_NODES`（18）。
- `prism_render_shading::layered`：新增 `LayeredTransportCost { operations, transport_nodes,
  transport_scopes, terminal_evaluations, leaf_branches }` 与
  `CompiledLayeredResponse::transport_cost()`，计数由降级工作确定性得出，不依赖时钟。
- 门禁测试（3 拓扑）：mix-two-rough-layers 13 nodes / 6 scopes / 4 leaf_branches /
  40423B static / 44894B bound；coverage-two-layer 14 / 7 / 4 / 44916B / 49184B；
  rough-layer-over-mix 17 / 5 / 4 / 37576B / 40310B。静态与 bound body 均 naga 30
  parse+validate，<56 KiB 测试上限与 64 KiB 硬上限；plan caps（nodes ≤18、scopes ≤20、
  leaf branches ≤8、lobe 权重和=1）由测试断言。
- GPU 新增：`physical_gpu_nonlinear_rough_dag_static_fallback_matches_cpu`（12 用例，
  max_abs 0.000946 / max_rel 0.000959）与
  `physical_gpu_nonlinear_rough_dag_runtime_roughness_updates_match_cpu`（6 用例，
  max_abs 0.001823 / max_rel 0.000845）；既有 `physical_gpu_rough_*` 3/3 通过。

**17.7.44.3 验证与限制**

- 测试计数见 `docs/prism_material_pipeline_refactor_verification_zh.md` §8.63。
- 限制：时间预算仅在阶段边界截断，短预算下结果可能随机器时序变化；GPU 仅 Metal 实测；
  `cargo test -p prism_render_app` 非 lib 目标被既有无关 `native_bound_layers.rs` E0283
  阻断，`cargo test -p prism_editor_app --tests` 被既有 `controller_validation.rs`
  CloneCounter 问题阻断；`prism_render_shading` 1 项既有无关 golden 漂移失败。

#### 17.7.45 L10：分层表面字段矩阵与整图 PT 对拍（2026-12-25）

**17.7.45.1 终端表面字段与界面/拓扑 CPU↔GPU 矩阵**

- 新增 `pkg/prism_render_app/text/unit/lighting_gpu_layered_matrix.rs`（1376 行，5 个测试，
  经 `lighting_gpu_directional.rs` 接入），全部复用生产 compile/prepare/direct 路径。
- 覆盖：bound 2 层字段矩阵 16 case/14 active（thin film dielectric/metal、coat、
  coat+anisotropy、sheen、transmission、thin-walled transmission、anisotropy、subsurface、
  roughness、emission、coverage alpha=0.45、glint 惰性形状、coat+sheen+thin film 与
  aniso+coat+thin film 组合；active delta>1e-4）；界面静态 11 case（smooth/rough/TIR、
  吸收零/薄/厚、倾斜透射）；DAG 静态回退 5 case（Mix/Coverage/LayerOverMix）；惰性/
  fail-closed 与确定性预算 2 个 CPU-only 测试。
- 数值：字段矩阵 max_abs 0.011688 / max_rel 0.000929（HDR half 误差主导，每 lane 容差
  0.003）；界面 max_abs 0.003312 / max_rel 0.000815；DAG max_abs 0.002438 /
  max_rel 0.000760。预算：bound-2l 31819B、bound-3l 43096B、static-mix 42459/46890B、
  static-coverage 44949/49185B、static-layer-over-mix 37617/40309B，均 <64KiB 硬上限
  且 ≤56KiB 上限；源码确定性、brace、prepare/direct 次数、lobe 分配与 plan caps 均有断言。
- 已知 inert/unsupported：`glint_weight`/`measured_weight` 被
  `DirectionalOpticalTerminal::validate()` 拒绝（仅形状字段接纳且惰性）；
  `normal_variance` 仅接纳+惰性（分层传输暂无 variance-aware lobe）。矩阵未发现真实
  CPU/WGSL 不一致，未改生产代码。

**17.7.45.2 实时分层响应与独立参考 PT 整图对拍**

- 新增 `pkg/prism_render_shading/tests/layered_pt_image_parity.rs`（1484 行，2 测试，未改
  src）。24×24 height-field 图像（每像素独立 position/UV/法线/tangent/view/light，
  min cos_view 0.717、min cos_light 0.681），13 栈能量图 + 5 栈方向图；固定种子、显式
  per-stack 样本预算；输出 RMSE/PSNR/rel_rms/参考噪声/能量比/p50-p95-p99/max/最差像素/
  通道比。能量图 rel_rms：lambert 0.0000、metal 0.0079、smooth_thin 0.0208（参考噪声
  0.0214）、smooth_thick 0.0323（0.0312）、tir 0.0096（0.0091）与噪声底一致；rough 单层
  rel 0.0579–0.1110、ratio 0.9785/1.0040/0.9175；smooth_then_rough 0.0947/1.0721；
  three_layer 0.1845/1.1515；smooth_over_metal 0.1375/1.1296；rough_over_metal
  0.0890/1.0621；rough_0.4_white 0.0601/1.0083。方向图（可分辨 5 栈）rel：lambert 0.0000、
  metal 0.0011、smooth_thin 0.0123、smooth_thick 0.0090、tir 0.0096。每栈按窄带断言，
  未用统一放宽阈值掩盖已知近似差。
- 观察：实时 rough 传输路径枚举 `path_branches * branch_count`（`LOBE_SAMPLES=64`），
  K 个 rough 接口展开 64^K 条路径，three_layer 单次 evaluate_direct 约 170µs；这是既有
  求值器设计而非 bug，是测试预算与环境限制的来源。
- 参考仍只支持平面平行层栈与不透明 Lambert/GGX 导体基底；rough 点值方向图参考噪声大，
  仅对 5 个可分辨栈做方向图断言；three_layer 参考 16 spp/batch（噪声约 9.9%）。

#### 17.7.46 L11：外部介质语义与分层传输性能门禁（2026-12-28）

**17.7.46.1 外部介质：绝对 IOR 与外部吸收**

- 外部介质是**程序元数据**而不是新的 `OpticalOp` 变体：
  `ExteriorMedium { ior, absorption: [f32; 3], thickness }` 挂在
  `OpticalGraph`/`OpticalProgram` 的 `exterior: Option<ExteriorMedium>` 上。
  `None`（未声明）时拓扑 hash 与生成的 WGSL 源码**逐字节不变**；只有 `Some` 才在
  程序 hash 末尾追加 `0xE1` 标记与 ior/吸收/厚度，即“每种外部介质一条管线”。
  `ExteriorMedium::VACUUM` 是显式声明，语义上等价于未声明但会进入 hash。
- 语义：最外层界面的相对折射率由 `eta_b / exterior.ior` 给出；作者给的 `eta_a`
  与外部 ior 不一致时**显式失败**而不是静默按比值处理，容差
  `EXTERIOR_IOR_TOLERANCE = 1e-4`（相对），CPU 编译/运行期
  `LayeredEvaluationError::ExteriorMediumMismatch`、codegen
  `OpticalCodegenError::ExteriorMediumMismatch`、作者栈诊断
  `LayerStackSourceDiagnosticCode::ExteriorMediumMismatch`、校验报告 `ior_chain`
  四处口径一致。
- 外部吸收：厚度就是出射光程，由作者显式给出，`thickness = 0` 时精确无损；
  `beer_transmittance() = exp(-σ·d)`。CPU 在 `evaluate_values` 末尾对
  direct/transmission/emission 各乘一次，WGSL 在 `RegisteredResponse(...)` 的三个
  出射通道各乘一次（`prism_layer_exterior_beam`，`native_layered_primitives.wgsl`）。
  无吸收或未声明时 `exterior_beam == [1.0; 3]` 且跳过乘法，与今天逐位一致。
- 作者侧：`<prism_layer_stack>` 新增 `exterior_ior`（声明外部介质时必需）、
  `exterior_absorption`（缺省 0）、`exterior_thickness`（缺省 0）；缺失即真空、旧
  XML 兼容；只有吸收/厚度没有 ior 报 `MalformedDocument`；非法值报
  `InvalidExteriorMedium`。`LayerStackEdit::SetExteriorMedium { Option<..> }` 走同一
  原子提交路径，`LayerStackWorkbench::set_external_medium` 与 view v2 的 `exterior`
  字段暴露给编辑器。`LayerStackValidationOptions::exterior_ior` 降级为“栈未声明时的
  兜底”，已声明时以栈为准；新增 `exterior_medium` 检查，吸收外部介质时
  `white_furnace` 自动 Skipped（参考路径无法建模外部吸收）。

**17.7.46.2 分层传输性能门禁与证据契约**

- 新增 `pkg/prism_render_shading/tests/layered_performance_gates.rs`（1636 行，3 个
  集成测试，生产代码 0 改动），把“性能”拆成可判定的三层：
  1. **证据契约**：artifact 只序列化原始 `sample_ns,<n>` 与结构成本；百分位一律由
     消费侧按 nearest-rank（`rank = ceil(n·q/100)`，`index = rank − 1`）从原始样本
     重算。parse 显式拒绝 summary-only（p50/p95/p99/mean/median/summary/throughput）、
     未知键、重复键、缺字段、schema/producer/capture_scope/workload/mode 不符、
     非数值、样本数 < 32；伪造百分位报 `PercentileMismatch`；`source_bytes` 超
     `MAX_RESPONSE_BODY_BYTES` 报 `SourceTooLarge`。
  2. **确定性结构回归（无时钟）**：`operations` 与 `program.nodes()` 独立统计相等；
     `transport_nodes/scopes/terminal_evaluations` 与独立
     `DirectionalTransportPlan::compile` 相等；`leaf_branches` 由
     `path[i] = path[parent]·branch_count` 独立重算取 max 相等；线性栈精确成立
     `scopes = 1 + smooth + rough·8`、`terminal_evals = terminals − 1 +
     substrate_branches`；同程序两次编译成本完全相等且 `hash()` 不变；预算 0 报
     `TransportBudgetExceeded`；生成源码两次字节相同且 ≤ 64 KiB。
  3. **相对性能预算**：5 个 workload（smooth 单层 / rough 单层 / 2 层 / 3 层 / 静态
     回退 DAG）× 2 个入口（`evaluate_direct`、`integrate_direct_samples`），各 64 轮 +
     64 warmup。阈值全部相对且可由 env 覆盖：`PRISM_LAYERED_P50_RATIO_MAX`（默认 8.0，
     每 terminal 评估 ns 相对 smooth 单层）、`PRISM_LAYERED_P99_P50_RATIO_MAX`
     （默认 200.0，用于抓病态分布而非绝对性能）、
     `PRISM_LAYERED_INTEGRATE_OVERHEAD_MAX`（默认 4.0）。绝对 ns 上限只在显式设置
     `_P50_MAX_NS/_P99_MAX_NS` 时生效。env 经 `from_lookup` 注入，测试不改进程环境，
     并行安全；非数值/负数/∞ 报 `Malformed`。
- 实测（Apple M2 / Metal 4，两轮重复；绝对值随机器负载浮动约 2×，倍率稳定）：
  基线 smooth 单层 evaluate 每 terminal 3937.5 ns（1.00×），rough 单层 0.80×、
  2 层 0.38×、3 层 0.36×、静态回退 DAG 0.35×；`integrate` 入口开销 0.81–1.10×，
  p99/p50 最坏 15.2×（并发构建期尖峰，默认 200× 有余量）。所有倍率远低于默认阈值。

#### 17.7.47 L12：分层结构成本接入编译报告与不可信输入硬化（2026-12-28）

**17.7.47.1 分层结构成本进入编译报告（v4）**

- `COMPILE_REPORT_VERSION` 3 → 4，新增 5 个 `CompileResource`：
  `LayeredTransportOperations`、`LayeredTransportNodes`、
  `LayeredTransportScopes`、`LayeredTerminalEvaluations`、
  `LayeredLeafBranches`。旧 v3 报告的全部资源与预算语义不变，v4 只是**加字段**。
- 数值来源是**运行时同一份记账**而不是从 IR 形状二次推导：
  `compile_report::layered_transport_cost(&OpticalProgram)` 调用
  `CompiledLayeredResponse::compile` 后读 `transport_cost()`。IR 侧重算需要复刻编译器
  私有的一遍 active-op 决议，重复实现必然漂移，因此刻意共享。
- 三态语义明确且可判定：
  1. 程序**从不合成响应**（根不是 `Mix`/`Layer`/`Coverage`，例如 legacy 单 terminal
     快路径）→ 5 个资源 `Known(0)`。没有分层传输就是零成本，不是“不可测”；
     没有光学程序时 `absent_optical_costs` 同样记 `Known(0)`。
  2. 合成响应且编译成功 → 5 个资源 `Known(<count>)`，字段一一对应：
     `operations`（terminal/ParameterBlend/Mix/Coverage/有序界面总数）、
     `transport_nodes`、`transport_scopes`（界面路径上下文）、
     `terminal_evaluations`、`leaf_branches`（单条光路上粗糙分支数连乘的最大值）。
  3. 合成响应但分层编译拒绝 → 保持 `Unknown(NotDerivable)`。分层工作是真实的、只是
     此处未记账；DAG 本身并不证明编译器的求值集合，不能拿 IR 猜一个数。
- 预算不需要改任何生产代码即生效：`diagnostics::evaluate_budgets` 遍历合并 limits，
  `Known > limit` → `Exceeded` + `BudgetExceeded` 诊断 + `Rejected` 决策，
  `Known == limit` → `WithinLimit`（恰好等于上限算通过），`Unknown` →
  `Unverified` + `BudgetUnverified` + `Incomplete`。`compile_report_within_budget`
  的 limit 表可直接写这 5 个新资源。
- 暴露面：`LayerStackPreview.transport_cost: Option<LayeredTransportCost>`（降低后的
  program 的属性，因此**即使后续 bound 源码阶段阻塞发布也存在**，只有 lowering 失败
  或分层编译拒绝时才为 `None`）；`LAYER_STACK_WORKBENCH_VIEW_VERSION` 2 → 3，
  workbench 的 `preview.costs`/`preview.budgets` 自动带上这 5 项（`BTreeMap`/
  `Vec`，无结构变更）。
- 新增 `tests/compile_report_layered_cost.rs`（645 行，7 tests）：
  preview 成本与独立 `DirectionalTransportPlan::compile` 逐字段相等；预算恰等于上限
  通过、超 1 拒绝；`GpuTime` 仍 `NotMeasured` 且 `Unknown` 预算不得变成测量值；
  无分层输入与 legacy 制品记 `Known(0)`；层栈制品报告复用已存 preview 成本；
  workbench view 暴露 5 项成本与对应预算决策。

**17.7.47.2 不可信分层文档的边界硬化与 fuzz 证据**

- `LayerStack::from_xml` 把入参当**不可信**：三个显式上限 +
  新增 `LayerStackError::LimitExceeded { limit, observed, maximum }`。
  `limit` 是稳定名（`max_xml_bytes` / `max_layers` / `max_xml_depth`），
  `Display` 为 `layer stack limit '{limit}' exceeded: observed {observed}, maximum {maximum}`，
  拒绝理由不读 payload 即可判定。
  | 常量 | 值 | 语义 |
  |---|---|---|
  | `MAX_LAYER_STACK_XML_BYTES` | 1 MiB（1 048 576） | 借用的 UTF-8 字节长度，解析前常数时间拒绝，不复制、不建树 |
  | `MAX_LAYER_STACK_LAYERS` | 128 | `from_document_element` 在 `Vec::with_capacity` 之前、`insert_layer` 在每次编辑时都检查 |
  | `MAX_LAYER_STACK_XML_DEPTH` | 32 | 原始字节上的**单趟非递归**扫描，元素含 `<materialx>`(1)/`<prism_layer_stack>`(2)，真实栈只需 4 层 |
- 深度扫描（`scan_xml_depth`）刻意迭代且零分配：注释、CDATA、处理指令、标记声明整体
  跳过；`tag_end` 忽略引号内的 `>`；自闭合标签不计深度。递归在这里等于让 payload 先
  耗尽栈再报错，因此不许递归。畸形输入可能被误测深度（把 `InvalidXml` 说成
  `max_xml_depth`），只影响错误分类，不 panic、不按输入规模分配。
- 顺序是刻意的：字节数 → 深度 → 非有限字面量预扫描 → 解析。所有路径失败都
  **不修改** document/revision/undo/redo，也不留半成品栈。
- 新增 `tests/layer_stack_untrusted.rs`（867 行，13 tests）：字节/层数/深度三个上限
  各自“恰好通过 + 超 1 失败”；字节检查先于深度；注释/CDATA/PI/引号内 `>`/自闭合兄弟
  节点不计深度；编辑路径在满栈时拒绝增长；每个 `LayerParameter` 的恶意值都被拒且
  栈不变；`ContentHash` 溢出是 `MalformedDocument` 而不是 panic；稳定名与 `Display`
  被锁死；以及固定种子（xorshift64 `0x5eed_c0de_1234_5678`）2500 例结构化变异
  （截断/非法令牌含 `é 中 𝄞`/重复片段/删除片段/超长文本/加深嵌套/重复标签/良性空白
  与注释/撑到超限），全程 `catch_unwind`，断言只返回 `Ok/Err` 永不 panic，且被接受的
  文档 `to_xml → from_xml` 幂等且字节稳定。实测
  `2500 cases, 276 accepted, 2224 rejected, 469 limit rejections`。
- 未发现真实的既有 panic/越界，因此没有伪造“回归 bug”；本轮消除的是三条未设界的
  资源放大路径（解析前字节、子节点分配前层数、编辑时层数）。
- 行为变化（有意接受）：超过 1 MiB 的合法手写注释文档、嵌套 >32 的完整 MaterialX
  包装文档现在被拒；层数/深度上限优先于语义校验（129 个垃圾子元素报 `max_layers`
  而不是 `unexpected child element`）；`insert_layer` 先报 `InvalidIndex` 再报
  `max_layers`（更可诊断）。

#### 17.7.48 L13：发布前自动参考验证门禁与编辑器材质面板（2026-12-28）

**17.7.48.1 验证从“可调用 API”变成发布门禁（作者视图 v4）**

- 问题不是缺少验证，而是缺少**强制**：L9 交付的 `validate_layer_stack` 只是编辑器
  “按需可调用”的能力，作者可以保存、导出、交给下游一份从未验证或验证失败的作品，
  链路里没有任何一处会说“不”。L13 把这份证据接成发布前门禁。
- `LAYER_STACK_WORKBENCH_VIEW_VERSION` 3 → 4，
  `LayerStackWorkbenchView.validation: Option<LayerStackWorkbenchValidation>`，
  字段为 `validated_revision`、`stale`、`status`、`blocking`、`issues`、`error`、
  `report_version`。**`None` 表示从未验证**，不是“验证通过”——没有证据就不许伪装成
  通过。`stale` 由「记录 revision ≠ 当前 revision」与编辑置位两路共同判定，
  `blocking = stale || status.blocks_publish()`。
- 记录语义：`validate_and_record` / `validate_bounded_and_record` 写入“revision +
  完整报告”；任何成功编辑（`apply_edit`/`apply_edits`/undo/redo）**只把记录标脏、
  不清除**，因此人还能看到上一次测到的数字，而门禁会拒绝过期证据。验证失败不覆盖
  旧记录（避免把“上次通过”洗掉）。
- 门禁三态：`preview_for_publish(&self, profile, replacement) ->
  Result<LayerStackPreview, LayerStackPublishError>`。
  1. 栈读取失败 → `Stack(LayerStackError)`；
  2. 目标不 admit（含 bound 源码超 64 KiB、能力缺失等）→
     `Refused{PreviewBlocked}`，拒绝里带**原样报告**，因为既有诊断已经说明原因，
     不再叠一个新码；
  3. 否则查记录：无记录 → `ValidationMissing`，revision 不符或已标脏 →
     `ValidationStale`，`Failed` → `ValidationFailed`，`Incomplete` →
     `ValidationIncomplete`；只有 `Passed` / `PassedWithWarnings` 且新鲜才返回
     `Ok(preview)`。
  `LayerStackPublishRejection::is_rejected()` 为
  `PreviewBlocked | ValidationFailed`（硬拒绝，诊断 decision = `Rejected`）；
  `ValidationMissing/Stale/Incomplete` 是证据不足（`Incomplete`）。**没有任何一条
  分支会退化成静默通过**，这是本轮最重要的语义。
- 可判定性：验证驱动的拒绝在报告末尾追加稳定诊断
  `CompileReportDiagnosticCode::ValidationNotAuthorized`（声明在枚举末尾以保持既有
  确定序稳定），并重算 `report.decision`（`Rejected` > `Incomplete` > `Admitted`），
  因此只读报告也能判定“为什么被拒”。`LayerStackPublishRefusal` 暴露
  `reason`/`report`/`issues`/`diagnostics()`/`gate_diagnostic()`，`Display` 形如
  `layer stack publish refused (validation_failed): <reason>`。
- `LayerStackValidationStatus::blocks_publish()` 明确定义只有
  `Incomplete | Failed` 阻塞；`PassedWithWarnings` 允许发布并把警告留在报告里由人
  判断（例：`eta_a=1.0005` 对 `exterior_ior=1.0`，落在 1e-4 容差外、1e-3 失败阈内
  的 `ior_chain` Warn）。`tests/layer_stack_workbench.rs` 新增 7 个门禁测试覆盖：
  未验证 → `Incomplete`、`Passed` → `Ok`、`Failed` → `Rejected` +
  `ValidationNotAuthorized`（用 `expect_err` 锁死“不得返回 Ok”）、编辑后 stale →
  `ValidationStale`、`bounded_within(Duration::ZERO)` 预算耗尽 → `ValidationIncomplete`、
  预览阻塞先于验证判断、`PassedWithWarnings` 允许并保留报告。
- 已知代价：门禁读 `&self`、不写状态；`from_layer_stack` 之后必须先
  `validate_and_record` 否则一律 `ValidationMissing`（刻意的 fail-closed，旧调用方
  多一步）；视图里的验证摘要是**有损**投影（无逐 check 明细），完整报告需
  `recorded_validation()`。

**17.7.48.2 编辑器材质面板：外部介质、分层成本与验证摘要**

- 外部介质行：状态行
  `exterior medium: declared ior=… absorption=[…] thickness=…` 或
  `exterior medium: undeclared (implicit vacuum; first edit starts from ior=…)`。
  首次声明的基准取**最上层 interface 的 `eta_a`** 并 clamp 到 ≥ 1.0，让声明后 IOR
  链保持连续；吸收与厚度从精确无损（`[0,0,0]`、`0`）起步。
- 动作键 `material:exterior:declare|clear`、`material:exterior:ior`
  （`±0.01`）、`material:exterior:absorption`（每通道 `±0.05`）、
  `material:exterior:thickness`（`±0.01`）以及三个 `Commit` 文本框。所有编辑都经
  `LayerStackWorkbench::set_external_medium` 走原子编辑管线：失败只写 `status`，
  文档、revision、undo/redo 历史不变；成功后 `validation_is_stale()` 为真（复用
  workbench 的字段化 stale，不另造一套）。步进用 1e4 定点取整后再构造
  `ExteriorMedium`，避免 f32 累积误差把值推出合法域；非法输入（NaN/inf、`ior<=0`、
  负吸收、负厚度、吸收×厚度溢出）由 `ExteriorMedium::new` 在落盘前拒绝。
- 分层成本行：把编译报告里的 5 个 `LayeredTransport*` 资源渲染成
  `layered cost nodes: 17 budget=WithinLimit limit=1024`；`Known` → 数字、
  `Estimated` → `est n`、`Unknown` → `unknown`，`budget=` 取
  `WithinLimit|Exceeded|Unverified`，无决策时 `not_reported`，`Exceeded` 前缀 `! `。
  一项观测都没有时只给一行 `layered costs: unavailable (<reason>)`，原因按
  source blocker → blocking reason → “阻塞但未记账”/“本预览没有分层传输”排序，
  **绝不把 `Unknown` 渲染成 0**。
- 验证摘要行：`not run` / `passed (rev N)` / `FAILED (rev N) - codes: …` /
  `stale (last passed at rev N, current rev M)` / `error - …`。只读面板自身保存的
  报告与 `validation_is_stale()`，渲染期不重跑验证（面板绘制不能变成采样任务）。
- 布局约束：新增行整体放在既有 preview/layer 行**之后**。此前把新行插在 layer 行
  之前，4 个既有点击测试因 `material:layer:coat` 被挤出 900px 面板可视区而失败——
  这是可复现证据，说明面板布局是有行为契约的，不是纯样式。

#### 17.7.49 L14（一）：通用 DAG 循环式传输生成、薄膜干涉、绝对介质栈与可回放状态图（2026-12-28）

本小节交付四项能力，全部是"IR + CPU/代码生成 + 独立参考"三件套，GPU 数值与性能门禁在后续小节。四条线都遵守同一约束：**旧数据不回归**（无膜程序 hash 逐字节不变、无层栈程序的成本报告仍为 `Known(0)`、既有 1066 项材质测试全绿）。

##### 17.7.49.1 通用 DAG 的循环式分层传输生成

此前 WGSL 对 rough 接口按 scope 静态展开：线性层栈走 `emit_linear_transport` 的 8 瓣运行时循环，**其他图（Mix/Coverage 下的多层）**退回有界静态展开，两/三层就能吃掉数十 KiB，5 层直接 `SourceTooLarge`。

现在所有图统一走 `emit_dag_transport`：

- **每个 `Layer` 节点只发一份 `for` 循环体**（view 侧 `layer_b{i}`、light 侧 `layer_lb{i}`，上界恒为 8），子树在该循环体内展开一次；因此生成文本量 ∝ `(节点, scope)` 对数 + 每层固定循环头，**与瓣数乘积无关**。
- **记忆化键是 (canonical source index, scope id)**：同一 scope 下的共享子树只发一次，shared DAG 不再重复成文。
- `prism_layer_prepare` **只由 light pass 发一次**，view pass 只发 `layer_ce/layer_co`。这既是旧静态路径的"一次准备复用"语义，也把每 terminal 的 prepare/direct 从 2 次降到 1 次（着色成本减半，测试 `runtime_parameter_blend.rs:47/:92`、`directional_codegen/tests.rs:403` 锁死 N 层 = N+1 次）。
- 光侧恢复 `cd/ct/cb` 三条链：分支层 `var layer_cb{i}=vec3<f32>(0.0)`，平滑层 `let layer_cb{i}=layer_l_cin{i}*…`，累加 `layer_cb{i}+=layer_bw{child}*layer_l_cin{i}*…`；顺带修掉旧实现给 `layer_cb` 预置 top beam 的**重复计数**。
- 分支权重只进 `layer_l_so`（view 侧能量）与 beam 累加，light 侧 `layer_l_si` 不带权重（`!body.contains("layer_bw1*layer_l_si1")` 断言通过）；`r<=1e-6` 用宏观法线的守卫合并成单层 `if(layer_rough{j}>1.0e-6)`。
- 公式一致性靠**共享函数**而非复制：运行时调用 `prism_layer_branch_weight`（与 CPU/静态路径同一 helper、同一参数顺序）、`prism_layer_lobe_table`、`prism_layer_lobe_return`；瓣采样表 `layer_lobe_u1/cos1/sin1` 由 `rough_transport` 的 CPU 采样表烘焙，测试逐字断言 8 项与 16u 槽位。

**体积实测**（压缩后整段 body / 其中 transport 循环 / HEAD 对照）：

| 层数 | 整段 body | 仅 transport | HEAD 整段 | 备注 |
|---|---|---|---|---|
| 2 | 29 992 B | 19 861 B | 31 819 B | 64 KiB ✓ |
| 3 | 40 767 B | 27 046 B | 43 095 B | 64 KiB ✓ |
| 4 | 51 454 B | 34 146 B | 54 364 B | 64 KiB ✓ |
| 5 | 62 293 B | 41 373 B | ≈65.4 KiB（`SourceTooLarge`） | **首次可编译** |

transport 循环边际约 +7.1–7.2 KiB/层（线性），静态 8^4 展开是 4096 倍；64 KiB 硬上限**未提高**。naga 30 `parse_str` + `Validator` 覆盖 2/3/4/5 层 × roughness ∈ {0.0, 1e-8, 0.9, 1.0} × 两种 eta 顺序（1.0→1.5 与 1.5→1.0），全部通过。

`LayeredTransportCost` 语义随之更新（字段名未改，注释写清）：`operations` = 每个不同 (node, scope) 一份语句组；`transport_nodes/scopes` = 计划展开数量（分支维已成运行期循环变量）；`terminal_evaluations` = `prism_layer_prepare(` 调用数 = terminal 数；`leaf_branches` = CPU 参考用的 `interface_lobes` 乘积，GPU 只付 8 次循环迭代。

##### 17.7.49.2 薄膜干涉核心（IR + CPU 分层路径）

- `pkg/prism_render_material/src/thin_film.rs`：`FILM_CHANNEL_WAVELENGTHS_NM = [650, 550, 450]`、`film_reflectance(eta_a, eta_b, film, cosine)`、`film_transmittance(...)`，单层各向同性无损介质的 Airy 求和，`s`/`p` 分别用 `n cosθ` 与 `cosθ / n` 导纳后平均，`T = 1 − R` 精确互补。
- 退化约定（有测试锁死）：`cosine < 0`（传输已关闭/背面）→ `R=T=0`；`cosine == 0` 是**精确掠射极限** → `R=1,T=0`（与裸 Fresnel 极限一致）；两界面任一 TIR → `R=1,T=0`；Airy 分母退化 → 报全反射而不是相消比值；`thickness_nm == 0` 解析退化为直接 Fresnel（`|Δ| ≤ 1e-5`）。
- `optical.rs`：`ThinFilm { ior, thickness_nm }`（`new` 校验有限/正/非负）、`OpticalGraphBuilder::{film_interface, rough_film_interface}`、`OpticalProgram::interface_film`、`OpticalGraph::interface_film`（`from_program` 保留）。**膜是 Interface 节点的边信息，不新增节点**；hash 只在有膜时追加 `0xF2 + ior + thickness` 标记，**无膜程序 hash 逐字节不变**（旧 hash 复算测试对比 legacy 流）。
- CPU 分层路径 `pkg/prism_render_shading/src/layered.rs`：`map_interface`/`interface_beam`/`interface_branch_weight`/`interface_reflection_beam` 增加 `incident_ior: f32` 与 `film: Option<ThinFilm>`，逐通道用 Airy 量替换标量 Fresnel；内部 TIR 判定仍先于膜求值（膜不放宽临界角）。无膜调用传入 `None`，走原标量算式，行为不变。

##### 17.7.49.3 绝对介质栈与体积传输参考

- `pkg/prism_render_material/src/medium_stack.rs`：绝对 IOR 介质栈 `MediumStack { name, layers, substrate }`，`MediumLayer { ior, absorption, scattering, anisotropy, thickness, … }`；上限 `MAX_MEDIUM_STACK_LAYERS = 64`、`MAX_MEDIUM_STACK_BYTES = 64 KiB`、`MAX_MEDIUM_STACK_NAME_BYTES = 96`、`MEDIUM_LAYER_BYTES = 32`；`MediumStackError` 全为稳定枚举。派生量都带物理含义：`sigma_t = absorption + scattering`、`albedo = scattering / sigma_t`、`mean_free_path = 1 / sigma_t`、`attenuation(cosine)`（Beer–Lambert，含各向异性相位无关部分）；`interface_reflectance/exit_reflectance/validate_incident_ior` 用序列 IOR 链检查外部介质一致性（容差 `1e-4`）。版本化 `to_bytes/from_bytes`（首字节版本 + 长度前缀 + 上限先校验）、`content_hash()`。
- `pkg/prism_render_architecture/src/reference_pt/medium_stack.rs`：独立有界随机游走 `SlabMedium`/`MediumWalkBudget { max_events, max_draws, evaluation_walks }`，HG 各向异性散射（`MAX_HG_ANISOTROPY = 0.9`）、`SlabInterfaces`（开放/反射界面）、`SlabExit`、`SlabAnalytic` 解析对照。19 项测试覆盖：`sigma_s = 0` 时严格 Beer–Lambert、无损白炉 R+T=1、单界面极限无内反射、内反射严格高于单次透过、斜入射（cos 0.6）系列一致、透射沿 10 个平均自由程单调下降、同种子可复现、事件/抽样预算超限返回结构化错误、敌意随机源被拒。

##### 17.7.49.4 统一可回放材质状态图

`pkg/prism_render_material/src/state_graph.rs`：

- 类别固定 9 种（`Wetness, Snow, Ice, Oxidation, Contamination, Temperature, Scratches, Wear, Damage`，`MATERIAL_STATE_KIND_COUNT = 9`），**不用字符串键**；`MaterialStateValues` 是定长数组 + 稀疏转换，`Temperature` 用摄氏度并校验 `[-273.15, 10_000]`，其余在 `[0,1]`。
- `MaterialStateGraph { name, base, keys }`：`sample_at(time_ms)` 在 base 与关键帧之间**确定性线性插值**（f32 基本运算，早于首帧取 base、晚于末帧取末帧）；`push_key` 要求时间严格递增，重复时间报错而不是静默覆盖；`MAX_STATE_KEYS = 4096`、`MAX_STATE_NAME_BYTES = 96`、`MAX_EDIT_LOG = 1024`。
- 撤销/重做：`apply(MaterialStateEdit)` / `set_base` / `push_key` / `remove_key` / `undo` / `redo` 返回 revision，两个实例重放同一编辑序列得到相同 `content_hash()`（FNV-1a，NaN 一律拒收）。
- 版本化 `to_bytes/from_bytes`（`STATE_GRAPH_FORMAT_VERSION = 1`）：先读长度、先校验上限，截断/畸形输入只返回 `Err`；往返逐字节稳定。
- 网络同步：`diff_since(&other) -> MaterialStateDelta`（`STATE_DELTA_FORMAT_VERSION = 1`，新增/修改/删除关键帧列表）与 `apply_delta`，重复应用同一 delta 幂等。
- 运行时烘焙：`bake_channels(&values) -> BakedMaterialState`，把状态映射成**有物理含义**的光学量（湿润 → 降低 diffuse、提高光滑度；积雪 → 覆盖度 + 次表面近似；氧化 → 金属度偏移 + 粗糙度；损伤 → 覆盖度下降等），每个常量在源码里有量纲与来源注释，输出全部 clamp 到合法范围。

27 项集成测试（`tests/state_graph.rs`）覆盖：上限"恰好通过 + 超 1 失败"、时间倒退/重复时间/NaN/超长名字全部稳定报错且失败不改图、插值手算断言、确定性重放同 hash、往返逐字节稳定、固定种子畸形字节变异不 panic、delta 幂等与删除/新增正确、烘焙单调性与物理范围。

##### 17.7.49.5 已知限制

- **整段 body 不在 40/56 KiB 之内**（4 层 51 454 B、5 层 62 293 B）：瓶颈是每 terminal 的 bound 参数载荷（约 4.3 KiB/层，形状与 HEAD 相同），transport 循环本身已达标（34 146 / 41 373 B）。要压到 40 KiB 需新增 shader 侧参数打包原语，属于 `native_layered_primitives.wgsl` 的改动，本轮未做。
- **CPU 计划仍按 8^N 展开**：2/3/4/5 层实测 73/585/4 681/37 449 scopes；`interface_lobes` 与 GPU 瓣数一致（都 8），但 `transport_scopes/nodes` 是参考展开成本，不等于 GPU 成本。惰化需要改 `prism_render_shading` 的 CPU 求值器。
- **一般 DAG 的 CPU 分配仍会降瓣**（1/2/4/8，受 `MAX_EXPANDED_SCOPES=20`/`MAX_LEAF_BRANCHES=8`/`MAX_STATIC_EXPANDED_NODES=18` 约束）而 GPU 恒 8，成本报告会低估 GPU；线性栈两者一致。该不一致已在 `directional_transport.rs` 的字段/常量文档里明确标注。
- 同一子树出现在**不同 scope** 时仍各发一份循环体（新增 `shared_subtree_dag_emits_one_loop_body_per_shared_node` 覆盖的是同 scope 共享）。
- **薄膜只有核心与 CPU 路径**：WGSL 编码（把 Airy 量搬进生成代码）、作者层栈的膜参数与编辑器入口、`instance/schema` 的膜字段都未做；GPU 侧目前仍按标量 Fresnel。
- **介质栈尚未被分层路径消费**：`MediumStack` 是独立 IR + 参考随机游走，实时分层求值器仍用相对 `eta` 与吸收厚度，没有绝对 IOR 链/体积散射。
- **状态图没有几何/微位移联动、没有编辑器时间轴 UI、没有 GPU 通道消费**，烘焙输出目前只有 Rust 侧结构体。

#### 17.7.50 L14（二）：几何高光抗锯齿（法线方差）接入分层传输（2026-12-28）

高光闪振来自亚像素法线分布：受采样分辨率限制的紧凑高光会在帧间跳变。几何高光抗锯齿（specular AA）
的唯一正确语义是**把波瓣变宽到覆盖亚像素法线分布，且只允许变粗不允许变锐**。本节把它接进分层
光学传输，复用 `prism_render_shading::gi::specular_aa` 的既有参考实现，不新造数学。

**参数通路（未新增 ABI 字段）**：`DirectionalInputValue::Interface` 的第 4 个字（历史上被要求恒 0）
改为 `normal_variance`，`words() = [eta_a, eta_b, roughness, normal_variance]`，`validate()` 要求有限
且 `0..=1`；smooth 接口仍要求 `roughness == 0 && normal_variance == 0`，rough-capable 接口才接受非零。
因为旧数据第 4 字必为 0，解码即方差 0 = 精确恒等，`MATERIAL_ABI_VERSION` 刻意不升：旧读者会以
`layer_input{i}_3 != 0u` 拒绝新载荷，而不是误读。

**光学 IR**：`OpticalProgram` / `OpticalGraph` 新增 `interface_normal_variance(node) -> f32`（缺省 0），
`OpticalGraphBuilder::rough_interface_with_variance(eta_a, eta_b, roughness, variance)`，
`rough_interface` / `rough_film_interface` 委托为 0 且行为不变；`from_program` 保留；只有非零方差才在
program hash 里写 `0xF3` 标记，既有程序 hash 逐字节不变。

**滤波公式（CPU / WGSL 同一量）**：

```
base  = clamp(roughness, 0, 1)²  (下限 1e-4)
kernel = min(2 * variance, 0.18)          // DEFAULT_KAPPA_MAX
alpha_sq = base + kernel                   // 复用 filter_alpha_sq
filtered_roughness = sqrt(alpha_sq) 如果 variance > 0，否则原 roughness
```

WGSL 侧新增单个函数 `prism_layer_filtered_alpha_sq(roughness, variance)`（`native_layered_primitives.wgsl`），
代码生成按接口产出 `layer_var{i}` / `layer_fa{i}` / `layer_fr{i}` 三行，
**只替换宽度**——`ggx_lobe_sampling`/`layer_lobe_u1|cos|sin` 采样坐标不受影响；平滑接口的生成文本不含
`layer_var` 与滤波函数。方差 0 用 `select` 保持位精确（`sqrt(r*r) != r`）。CPU 侧在 `prepare_inner`
统一滤波一次，瓣法线、分支权重、`internal_return_factor`、`lobe_table`/`lobe_return`、多次散射
albedo 链与界面反射瓣全部继承同一宽度，不会重复滤波。

**作者与实例**：`LayerParameter::NormalVariance`（`normal_variance`，MaterialX `float`，Unitless/NonColor，
`0..=1`，动态且不影响置换），`LayerParameter::ALL` 8 项，`LayerOverrideNames` 6 个覆盖名
`optical:{node}:normal_variance`；rough-capable 接口在实例 schema 暴露可写 `OpticalInput(index, 3)`。

**体积**（静态 / bound，较改动前 bound 基线 +424/+647/+870/+1093 B，约 +217 B/接口）：

| 层数 | 静态 | bound | 旧 bound |
|---|---|---|---|
| 2 | 28188 | 30416 | 29992 |
| 3 | 37942 | 41414 | 40767 |
| 4 | 47606 | 52324 | 51454 |
| 5 | 57403 | 63386 | 62293 |

5 层仍在未提高的 64 KiB 上限内（余量 2150 B）。

**验证**：material `--lib` 1069 / `--tests` 136；shading `--lib layered` 58、`--tests` 46；authoring
`--lib --tests` 196；naga 30 对 2/3 层 × 方差 {0, 0.1, 1.0} 的生成体做 parse + validate，并有一条测试
强制代码生成测试桩里的滤波函数与出厂 WGSL 文本完全一致（防漂移）。

**限制**：①方差是**作者/实例给定**的，没有屏幕空间导数路径（`delta_alpha_sq_from_derivatives` 在分层
路径里未被使用），也没有从法线贴图/纹理自动估计；②方差 > 0 时 CPU 用 `max(sqrt(alpha_sq)², 1e-4)`、
WGSL 提升的瓣框架直接用 `alpha_sq`，两侧只到约 1 ulp 一致（方差 0 位精确）；③CPU `ggx_ndf` 下限
`1e-3` 与 WGSL 反射瓣下限 `1e-4` 的既有差异未动（roughness ≥ ~0.032 时一致）；④未做 GPU 数值验证，
只有 naga 与文本一致性；⑤间接光/SSR 不消费该方差。

#### 17.7.51 L14（三）：分层接口的各向异性 GGX 波瓣（2026-12-29）

分层栈里除终端表面之外，真正决定高光形状的第二个自由度是**接口**的微表面分布。此前接口只有各向同
性粗糙度（`interface_roughness` + 前者引入的法线方差）；本节把 OpenPBR 的各向异性映射接进接口，
形成"方向性高光 + 各向同性能量积分"的分层模型。

**光学 IR（静态、影响置换，不做运行时覆盖）**：

- `InterfaceAnisotropy { anisotropy, rotation }`，`ISOTROPIC` 常量与 `new(anisotropy, rotation)`；非有限值
  与 `anisotropy ∉ [0,1]` 拒绝；**旋转做归一化**（`(-π, π]`）而不是拒绝——转一整圈是同一朝向，归一化让
  program hash 稳定。
- `OpticalGraph`/`OpticalProgram` 各带 `interface_anisotropy(node)` / `interface_anisotropy_or_isotropic`、
  `from_program` 保留；只有 rough-capable 接口携带，否则 `InvalidValueReason::AnisotropyRequiresRoughness`。
- 构造器：`anisotropic_rough_interface`（旋转 0）、`anisotropic_rough_interface_with_rotation`、
  `anisotropic_rough_interface_with_variance`（与法线方差组合）；五个既有构造器都不写映射，所以既有
  program hash 与文本逐字节不变。非零各向异性在 hash 里写新标记 `0xF4`。

**公式（CPU 与生成 WGSL 同一表达式，复用 OpenPBR remap）**：

```
alpha   = max(roughness², 1e-3)
aspect  = sqrt(max(1 - 0.9·anisotropy, 1e-4))
alpha_t = max(alpha / aspect, 1e-3),  alpha_b = max(alpha · aspect, 1e-3)
D_aniso : rad = alpha_t·alpha_b·((h_x/alpha_t)² + (h_y/alpha_b)² + h_z²),  D = 1/max(π·rad², 1e-8)
Lambda(w) = 0.5·(sqrt(1 + ((alpha_t w_x)² + (alpha_b w_y)²)/w_z²) - 1),  G2 = 1/(1 + Λv + Λl)
lobe    : tanθ = sqrt(u1/(1-u1)); x = alpha_t·tanθ·cosφ, y = alpha_b·tanθ·sinφ, 归一化后转 +rotation
```

- 采样坐标仍是**同一张确定性表**（`ggx_lobe_sampling(index, 8)` 取 u1 极角、u2 方位），因此各向异性只改变
  分布形状不改变坐标序列；`alpha_t = alpha_b = alpha` 时代数恒等于旧的各向同性公式，代码对 isotropic
  接口**短路回 `ggx_lobe_normal`**，所以 `anisotropy == 0` 对每个 index/count/roughness 都位精确
  （用 `to_bits` 钉住 roughness {0, 1e-8, 0.05, 0.1, 0.35, 0.6, 0.9, 1.0} × count {1,2,4,8}）。
- 高度相关 Smith 必须**先求和再取倒数**（朴素写法有 2 ULP 的非对称误差，已实测）。
- CPU 侧集中在 `rough_transport::InterfaceAnisotropyGgx`（`ndf`/`smith_g2`/`lobe_normal`/
  `equivalent_isotropic_roughness`）；`layered.rs` 用它算接口瓣法线与连续接口反射瓣。
- WGSL 侧在 `directional_codegen/transport.rs`：每接口提升的正交框架 + 烘焙旋转字面量、
  `aniso_lobe_local`、`emit_anisotropic_reflection_lobe`；选择是**编译期按接口**决定，不是运行时分支，
  这正是各向同性体积保持不变的原因。

**刻意近似（已在模块文档与代码注释里写明）**：共享能量积分——`prism_layer_branch_weight` /
`interface_branch_weight`、`lobe_table`/`prism_layer_lobe_table`、`internal_return_factor`、
多次散射增益与 albedo 链——**保持各向同性**，用等价各向同性粗糙度 `(alpha_t·alpha_b)^0.25` 求值。
因此各向异性只重新分布高光形状，不改变每条分支的能量分配。把它们各向同性地表化需要新 shader 原语，
并会突破 64 KiB 预算。

**作者**：新增两个参数 `InterfaceAnisotropy`（`0..=1`）与 `InterfaceRotation`（`-π..π`），
`LayerParameter::ALL` 为 10；两者都是**静态**（`dynamic: false`、`affects_permutation: true`），
不进 `is_dynamic`、不给运行时覆盖名（仍 6 个）。XML 总是写出、缺失默认 0、越界/非有限报
`InvalidValue`；`lower()` 仅在各向异性非零时才走各向异性构造器——**零各向异性栈保持原 program hash**。

**体积**（各向同性 bound **不变**，已由测试钉住；全部各向异性 anisotropy 0.85 / rotation 0.4 / r 0.35）：

| 层数 | 各向同性 bound | 全各向异性 bound | transport 部分 |
|---|---|---|---|
| 2 | 30416 | 33411 | 22794 |
| 3 | 41414 | 45923 | 31462 |
| 4 | 52324 | 58319 | 40017 |

约 +1500 B/各向异性接口。**5 层全各向异性会超 64 KiB 硬上限**（`compile_bound_directional_response_body`
报 `OpticalCodegenError::SourceTooLarge`，外推 ≈70.7 KiB）；按设计本轮**不悄悄降质**，测试断言这条拒绝。
混合栈在约 ≤4 个各向异性接口内仍在上限内，5 层带一个各向异性接口没问题。

**编辑器**：`prism_editor_app/src/desktop_ui/material_panel.rs` 的 `parse_parameter_value` 补上
`InterfaceAnisotropy`/`InterfaceRotation`，并顺带补上前一轮漏掉的 `NormalVariance`
（同一个 `Scalar` 分支），否则面板在新增参数时会因 E0004 无法编译。

**验证**：material `--lib` 1079、authoring `--lib --tests` 200、layered `--lib layered` 61、
`prism_editor_app --lib` 107、shading 六个分层集成二进制 47 全绿；naga 30 对 2/3 层各向异性
（anisotropy {0, 0.3, 0.9} × roughness {0.1, 0.6} × rotation {0, −0.7, 2.0}）parse+validate。

**限制**：①各向异性是**静态**的（要运行时覆盖需新增动态槽、ABI 与运行时分支）；②能量积分仍各向同性；
③各向异性属于**接口**而非表面（表面各向异性 GGX 已存在于 `gi/anisotropy`）；④**光谱渲染不在本轮范围**——
各向异性按 RGB 传输求值，没有任何波长依赖。

#### 17.7.52 L15：薄膜干涉的实时生成 WGSL、作者参数与编辑器入口（2026-12-29）

薄膜干涉此前只存在于独立参考 PT 与 CPU 分层求值器（§17.7.49.2）。本节把它推进到**实时生成路径**：
一条线材质作者参数 → `ThinFilm` → 光学 IR 边元数据 → 生成 WGSL 中的 Airy 求值，CPU 与 WGSL 逐通道一致，
作者工具与编辑器面板可直接编辑。

##### 17.7.52.1 光学 IR 的单点准入

`OpticalGraphBuilder` 新增 public `layered_rough_interface(eta_a, eta_b, roughness, normal_variance,
anisotropy, film)`，把内部 `push_interface` 的五个可选元数据（粗糙度、法线方差、各向异性、薄膜）收成
一个作者入口。它只在非默认值时才写入 `interface_*` 映射，因此

- 没有薄膜、没有各向异性、方差为零的层栈，其 `OpticalProgram` hash 与 `rough_interface_with_variance`
  路径**逐字节相同**（作者工具测试钉住这一点）；
- `ThinFilm::new(ior, thickness_nm)` 仍校验 `ior` 有限且为正、`thickness_nm` 有限且 ≥0；`thickness_nm == 0`
  视为"无薄膜"，在解析上退化为直通 Fresnel，因此"只写折射率、不写厚度"不改变程序。

##### 17.7.52.2 实时 WGSL 的 Airy 求值

`native_layered_primitives.wgsl` 新增（纯增量，既有函数签名不变）：

- `struct NativeLayerFilm { reflectance: vec3<f32>, transmittance: vec3<f32> }`；
- `prism_layer_film(incident_ior, exit_ior, film_ior, thickness_nm, cosine) -> NativeLayerFilm`
  ——RGB = 650/550/450 nm 三通道、s/p 平均的 Airy 强度；相位 `4π n_f d cosθ_f`；
  `R = clamp(0.5*(R_s + R_p), 0, 1)`、`T = 1 - R`，逐通道 `1 - R` 保证无损；
- `prism_layer_film_reflectance(...)`、`prism_layer_film_beam(...)`、
  `prism_layer_map_interface_film(...)`（先调用原有 `prism_layer_map_interface`，再覆写 `beam`）、
  `prism_layer_branch_weight_film(...)`。

退化约定与 CPU `thin_film` 完全对齐：入射侧 IOR 非有限、`cosine` 非有限、`cosine < 0`（关闭面）→ `R = T = 0`；
`cosine == 0`、`sin_1 >= 1`（入射侧 TIR）、`sin_2 >= 1`（出射侧 TIR）→ `R = 1, T = 0`；
`thickness_nm < 0` 或非有限 → `R = 1, T = 0`。这与裸 Fresnel 的物理极限一致：

| 情形 | 裸 Fresnel | 薄膜 |
|---|---|---|
| `cosine < 0` | 不适用 | `R = T = 0` |
| `cosine == 0` | `R = 1, T = 0` | 同 |
| `cosine` 任意正 | Fresnel 曲线 | Airy 振荡，`R + T = 1` |

##### 17.7.52.3 生成器的接线

`directional_codegen/transport.rs` 为每个接口记录 `LayerInfo.film`；有薄膜时

- 视图与光照两侧都改用 `prism_layer_map_interface_film` / `prism_layer_branch_weight_film`，
  绝对入射 IOR 取自程序的外部介质（`ExternalMedium`，缺省为真空），`film_ior` / `film_nm` 烘焙成字面量
  （静态路径）或读自参数块（绑定路径）；
- 连续反射瓣从标量 Fresnel 换成逐通道 `prism_layer_film_reflectance`，`layer_rr` 由标量变为 `vec3`；
- 无薄膜接口的 `{extra}` 为空串、函数名不变，因此已有层栈的源码**字节完全不变**（测试用源码哈希与字节数钉住）。

覆盖率通道不搬运 beam，故 `directional_codegen/coverage.rs` 不注册薄膜寄存器，字节不变。

##### 17.7.52.4 作者参数与编辑器入口

`LayerParameter` 增至 `ALL: [Self; 12]`，新增 `FilmIor`（`float`/`Unitless`/`NonColor`，范围 `1.0..=4.0`）、
`FilmThickness`（范围 `0.0..=2000.0` nm）。两者都是**静态**参数（`dynamic: false`、
`affects_permutation: true`、`STATIC_INVALIDATION`），因为它们烘焙进生成的 WGSL；动态覆盖名仍是 6 个，
薄膜不新增运行时覆盖名。`LayerSpec` 默认 `film_ior = 1.5`、`film_thickness_nm = 0.0`；XML 总是写出两个输入
（无损往返），旧文档缺少这两个输入时按默认值解析。`lower()` 改为单一 `layered_rough_interface` 调用。

编辑器 `material_panel` 的参数行由 `LayerParameter::ALL` 自动渲染，动作键为
`material:layer:{id}:param:film_ior|film_thickness`，短名为 `film_n` / `film_d`。

##### 17.7.52.5 验证

| 套件 | 结果 |
|---|---|
| `prism_render_material --lib` | **1084 passed / 0 failed** |
| `prism_render_material --tests` | **136 passed / 0 failed**（11 个二进制） |
| `prism_render_material_authoring`（全 17 个二进制） | **201 passed / 0 failed** |
| `prism_editor_app --lib` | **107 passed / 0 failed** |
| `prism_render_app --lib` 定向 GPU | `physical_gpu_filmed_layers_match_cpu_interference_response` **1 passed**（12 次 GPU 运行，静态+绑定各 6） |

GPU 对拍（Apple M2 / Metal，6 个层栈 × 静态与绑定两条路径）：`[film] tested=12
max_abs=0.003877 max_rel=0.000762`，其中 5 个有薄膜的层栈还断言「薄膜必须改变响应」
（与同一栈的无薄膜版本 `direct` 差 > 1e-3），确保薄膜真的参与而不是只通过编译。
另有 naga 30 parse+`Validator` 覆盖 7 个薄膜栈（smooth+film、rough+film、2 层双层膜、1 nm 极薄、
4000 nm 极厚、掠射 `cos = 1`、TIR 1.52→1.0）的静态与绑定两条路径；
一个 Rust 镜像把 `prism_layer_film` 的公式与 `thin_film::film_reflectance/transmittance` 在 700 组
`(eta_a, eta_b, film_ior, d, cos)` 上对拍，误差 < 1e-5。

字节尺寸（roughness 0.5/0.35，膜 1.38@180 nm）：有薄膜 transport 2/3/4 层
19777/26937/34033 B，无薄膜 19799/26953/34022 B（薄膜可能更小：标量 Fresnel 块被一条
`prism_layer_film_reflectance` 调用替代）；绑定 body 30558/41648/52671 B，全部远低于 64 KiB。

##### 17.7.52.6 仍未完成

1. **多次散射增益仍是标量**：分支权重、出射 beam、反射瓣都已是逐通道薄膜能量，但 `layer_gain` /
   `layer_l_gain` 仍由标量反射率驱动，强色散薄膜的多次散射项会略偏（能量仍有界）。
2. 薄膜是接口级、静态的：没有运行时厚度/折射率覆盖、没有纹理驱动的厚度，也没有作者曲线。
3. CPU 与 WGSL 的 `cos_t` 来源不同（WGSL 用 `cosine / angular_ratio` 反解，CPU 用 `sqrt(1 - sin²)`），
   镜像测试证明两者在 f32 舍入内一致。
4. 覆盖率通道不注册薄膜寄存器（不影响正确性，只是不搬运）。
5. 未做 GPU 性能预算与跨后端数值门禁。

#### 17.7.53 L15（二）：绝对介质栈接入分层传输（2026-12-29）

`pkg/prism_render_material/src/medium_stack.rs` 自 L14 起就有绝对参与介质 IR（每层绝对折射率 +
逐通道 `sigma_a`/`sigma_s` + 米制厚度 + 基板标记），但它与生产分层路径之间没有桥：`LayerStack`
存的是 `(eta_a, eta_b)` 相对对，两者各自被 L14/L11 的测试覆盖，却从未互相校验。本轮补上这条桥，
并把它放在**唯一**的翻译点，避免每个调用方各自重推一遍绝对/相对换算。

新模块 `pkg/prism_render_material_authoring/src/medium_stack.rs`（458 行，`pub mod medium_stack;`
注册于 `src/lib.rs`），`lower_medium_stack` / `to_layer_stack` 下行，`LayerStack::to_medium_stack`
上行。

##### 17.7.53.1 接口记账：`N` 个介质 → `N + 1` 个层规约

`MediumStack` 的接口定义是"相邻两个绝对折射率构成一个界面，基板最多拥有一个界面"，也就是 `N` 层
介质拥有 `N` 个成对界面**加上**一个层本身够不到的远界面（`MediumStack::exit_ior`）。`LayerStack`
没有这种拆分：层规约**就是**界面，脱离界面的层不存在。因此下行必然产出 `N + 1` 个层规约：

| 层规约 | 接口 `(eta_a, eta_b)` | 介质 |
| --- | --- | --- |
| `medium_layer_k`（`k < N`） | `(外部 \| medium[k-1], medium[k])` | `medium[k]` 的 `(sigma_a, thickness)` |
| `substrate_interface` | `(medium[N-1], exit_ior)` | 空（`[0.0; 3]`、`0.0`） |

末尾这个规约拥有远界面，其透射侧是 `MediumStack::exit_ior`：`Transmissive` 基板时就是外部折射率
（体在外部介质中闭合），`Opaque` 时是基板自身折射率。这是**同时**满足"最外层 `eta_a` 等于声明外部
折射率"与"最内层 `eta_b` 等于基板透射侧折射率"的唯一形态。64 层上限只产生 65 个规约，远低于
`MAX_LAYER_STACK_LAYERS = 128`。

调用方给 `N + 1` 个 `SurfaceIdentity`（最后一个既作远界面规约的表面，又作 `LayerStack::substrate`，
因为层 IR 没有"裸界面"节点）。由此产生的记账结果已文档化：基板闭包自身的 BSDF 既被算作远界面的
直接响应、又出现在其子树里，这是层模型自身的记账口径，不是桥引入的偏差。

##### 17.7.53.2 以拒绝代替静默代入

1. **绝对链路**：入射侧从 `MediumStack::exterior()` 起算，逐层把 `eta_b` 传给下一层的 `eta_a`，
   不做任何"就近取整"。
2. **上行必须自洽**：顶层 `eta_a` 要对得上声明外部折射率（`ExteriorMedium::matches_ior`）；相邻两层
   `layers[k].eta_b` 与 `layers[k+1].eta_a` 必须在 `EXTERIOR_IOR_TOLERANCE = 1e-4`（按参考量归一）
   内同指一个绝对折射率。超差即 `InterfaceChainMismatch { upper, upper_eta_b, lower, lower_eta_a }`
   或 `TopInterfaceExteriorMismatch { layer, eta_a, exterior_ior }`，两侧层名与数值都写进错误里；
   容差与评测器自身的 `eta` 比值诊断同源，所以桥与运行时的边界永远一致。
3. **远界面不得携带介质**：最后一个规约若写了吸收或厚度，返回
   `SubstrateInterfaceCarriesMedium { layer }`，而不是把它当体处理。
4. **散射精确拒绝**：`LayerStack` 只有 `sigma_a`，评测器也只做 Beer 衰减。任何通道的 `sigma_s`
   非零（**恰好** `0.0` 才通过，`1e-30` 也拒绝，不加 epsilon）都返回
   `ScatteringUnsupported { layer, sigma_s }`，因为极小散射系数同样改变层栈无法表达的物理。
5. **不可表达项**：`MediumStack` 没有粗糙度/各向异性/薄膜字段，故下行界面恒为光滑（这是画质缺口，
   不是 bug：要光滑以上外观时，先下行成形、再用 `LayerParameter` 把界面参数化）；`Opaque{ior}`
   与外部折射率索引匹配时与 `Transmissive` 产生完全相同的远界面，上行按 `Transmissive` 读回并
   记录取舍（信息论上不可恢复）；空栈下行成"仅基板"的 0 规约栈，上行把基板标记归一为 `Transmissive`。

##### 17.7.53.3 实时一致性证据（纯 CPU）

1. `lowered_stack_evaluates_like_the_authored_equivalent`：手写等价栈（数字不来自下行）与下行结果
   的 `to_xml()` 逐字节相同、`program.hash()` 相同；视角 `[0°, 30°, 50°]` × 光源
   `[180°, 150°, 0°]` × 界面粗糙度 `[0.0, 0.15, 0.4]` 全网格上 `direct/transmission/emission/alpha`
   差 ≤ 1e-7，并断言传输通道确实非零（证明该 lane 真的被走到）。
2. `absorption_only_stack_matches_the_reference_slab`：与 `reference_pt::medium_stack` 的
   `sigma_s = 0` 解析极限对拍。用同几何零吸收对照归一（抵消终端单位透射与 `2/π` 约定，对照值
   `0.63661957 = 2/π`），只留容积项：`sigma_a = [2.0, 1.0, 0.5]` 时实测
   `0.96078944 / 0.98019867 / 0.99004984`，与 `single_pass² = exp(-2τ)`（`τ = [0.02, 0.01, 0.005]`、
   厚度 0.01 m）差 < 1e-5；厚度翻倍时比值等于 `single_pass⁴`（≤ 1e-5），验证 Beer 对路径长度线性；
   实时通道恒 ≤ 解析 `transmittance`（后者含 `1/(1-F²E²)` 内反射级数）。
3. 约定差异已文档化而非算作缺陷：折射界面（η = 1.5）时实时通道还叠加了 shading crate 自己的逐方向
   界面权重（零吸收对照 0.61834186 vs 索引匹配 0.63661957，比值 0.97129，既不等于 `T² = 0.9216`
   也不等于 `T²/η² = 0.4096`），因此 Fresnel 配置只断言"只减不增、通道序保持、高于双面 Fresnel 下界"。

##### 17.7.53.4 测试与验证

`tests/medium_stack_bridge.rs`（1036 行，17 项）：绝对链 `[(1.0,1.33),(1.33,1.5),(1.5,1.0)]`、更密
外部介质（1.5）、无损往返、断链报 `(medium_layer_0, 1.4, medium_layer_1, 1.33)`、半容差通过/四倍
容差拒绝、顶层对不上外部（1.0 vs 1.33）且清除外部时按真空读回、远界面携带介质被拒、表面数不匹配
（3 vs 2 / 4）、透射 vs 不透明基板与 `Opaque == 外部` 取舍、空栈双向一致、散射（含 `1e-30` 与参考
`SlabMedium::analytic` 交叉验证）、零厚度介质仍是界面、64 层 → 65 规约 ≤ 128、XML 保真 + 下行幂等、
固定种子 `0x5eed_1234_9abc_def0` 的 **1024** 例模糊（0–8 层、外部 1.0–2.0、折射率 1.0–2.5、含
零厚度与不透明基板）全程无 panic 且逐例校验界面链按 f32 拷贝闭合。

`cargo test --offline -p prism_render_material_authoring --jobs 1` 全 crate **218 passed / 0 failed**
（lib 21、artifact 17、archetypes 2、compile_report_layered_cost 7、evaluator 12、layer_stack 21、
layer_stack_artifact 11、layer_stack_exterior 9、layer_stack_session 5、layer_stack_untrusted 13、
layer_stack_validation 10、layer_stack_workbench 18、materialx 33、medium_stack_bridge 17、
openpbr_reduction 4、optical_reference 11、procedural 7）。改动文件 rustfmt 干净。

##### 17.7.53.5 仍未完成

1. 下行界面恒光滑：`MediumStack` 没有粗糙度/各向异性/薄膜，多粗糙度对比只能在手写等价栈上做，
   下行路径本身表达不了；要端到端粗糙需先扩展 `MediumLayer` 或增加"外观参数覆盖"第三张表。
2. 散射（`sigma_s > 0`）按契约拒绝，实时侧仍无 delta/多散射近似通道（参考侧已有随机游走）。
3. 基板闭包身份复用导致其自身 BSDF 直接响应被计一次（层模型记账，已文档化）。
4. `Opaque{ior}` 与外部折射率匹配时与 `Transmissive` 不可区分（信息论限制）。
5. 未做 GPU 侧证据与性能门禁（本轮限定 CPU 桥接）。

#### 17.7.54 L16（一）：光谱模式——CIE 1931 积分、hero wavelength 与薄膜光谱响应（2026-12-29）

此前所有颜色运算都停在三个固定通道（`FILM_CHANNEL_WAVELENGTHS_NM = [650, 550, 450]`）。三通道是
编码，不是物理：薄膜的 Airy 条纹对波长是连续函数，通道取样在强色散膜上会把红通道低估近 5 倍
（下文实测）。本轮在 CPU 材质层加一条真正的光谱路径，并把"三通道是它的近似"写成可测的断言，
而不是并排放两套代码。

新模块 `pkg/prism_render_material/src/spectral.rs`（677 行，`pub mod spectral;` + 一组重导出，
`lib.rs` 只加这两处）。

##### 17.7.54.1 约定（全部写进模块文档）

* 波长单位 nm，CIE 1931 2° 观察者，5 nm 网格覆盖 360–830（`CIE_SAMPLE_COUNT = 95` 项，
  `CIE_1931_2DEG_CMF`）；`cie_xyz_at` 线性插值，**表外返回 `[0, 0, 0]`**（不钳位、不外插）。
* 积分用复合梯形：两端点半权（2.5 nm），其余 5 nm；`CIE_TRISTIMULUS_INTEGRALS_F64` 同时给出
  f64 参考值，`TRISTIMULUS_INTEGRALS` 是 f32 版本。
* 参考白是等能光源 E，按 `∫ȳ = 106.857025` 归一到 `Y = 1`（`PERFECT_DIFFUSE_WHITE_XYZ`），
  再逐通道除以 `PERFECT_DIFFUSE_WHITE_LINEAR_SRGB`，于是常数 1 光谱精确得到 `[1, 1, 1]`。
* 矩阵是 sRGB **D65**（`XYZ_TO_LINEAR_SRGB` / `LINEAR_SRGB_TO_XYZ`），所以 E 白经矩阵后是
  `[1.2050667, 0.94821674, 0.90897304]`；这是对角校准，不是色适应，文档明确标注。
* `xyz_to_linear_srgb` **不钳位**，超出色域的光谱会出现负通道（文档行为，测试固化）。

##### 17.7.54.2 薄膜的波长入口（不新增第二条公式）

`pkg/prism_render_material/src/thin_film.rs` 把波长无关的部分抽成 `AirySetup`
（`Closed` / `TotalReflection` / `Resolvable { r01_s, r12_s, r01_p, r12_p, phase_scale }`），
波长只进 `phase = phase_scale / λ`：

* `film_response_at(eta_a, eta_b, film, cosine, wavelength_nm) -> (f32, f32)`、
  `film_reflectance_at` / `film_transmittance_at`；
* 原 `film_reflectance` / `film_transmittance` 变成三通道包装，热路径仍只做**一次** setup 评估；
  `FILM_CHANNEL_WAVELENGTHS_NM` 与 `AIRY_DENOMINATOR_EPS` 未改，650/550/450 的数值被新测试钉住
  （光谱工作无法悄悄移动实时路径）；
* 退化约定与三通道路径完全一致：`closed`（背面/非法入射）→ `(0, 0)`；非法厚度、掠射、
  两侧 TIR → `(1, 0)`；非有限或非正波长 → `(0, 0)`。

##### 17.7.54.3 光谱与三通道的实测偏差

`eta_a = 1.0, eta_b = 1.5, cosine = 1.0`，最大通道绝对偏差：

| 膜 | 偏差 |
| --- | --- |
| `(1.33, 60 nm)` 粗条纹 | 7.4e-4 |
| `(1.38, 100 nm)` | 5.1e-4 |
| `(1.45, 140 nm)` | 5.2e-4 |
| `(1.52, 180 nm)` | 3.9e-4 |
| `(1.38, 0 nm)`（退化为裸 Fresnel 0.04） | 7.5e-9 |
| `(2.0, 200 nm)` | 0.0207 |
| **`(2.35, 700 nm)` 强色散** | **0.1927** |

强色散那一行是这一轮的存在理由：三通道 `[0.054958, 0.041340, 0.258520]` vs 光谱
`[0.247656, 0.177166, 0.204493]`，红通道差近 5 倍。测试 `strong_dispersion_film_deviates_from_the_three_channel_path`
断言该差 > 0.10，粗条纹一致性测试断言 < 10%。

##### 17.7.54.4 hero wavelength

`HERO_WAVELENGTH_SAMPLES = 4`、`CUMULATIVE_Y_BAR`（对 `ȳ` 做逆 CDF 分层抽样）、
`hero_wavelength(sample_index, sample_count, seed)`、`hero_weight(λ) = cie_xyz_at(λ) / pdf(λ)`
（按 `∫ȳ` 归一，故常数光谱下无偏）、`hero_estimate_xyz` / `hero_estimate_linear_srgb`。

实测：常数 1 光谱，N = 1024 最差 2.93e-2（Z 通道，因深蓝 `z̄/ȳ ≈ 60`），N = 4096 最差 5.0e-3，
N = 16384 最差 1.22e-3；光滑窄带（σ = 6 nm @ 550）对 0.25 nm 参考的 Y 相对误差 1e-5，而 5 nm
确定性梯形本身有 9e-4 误差。**已知混叠**：窄于一个网格步长的特征（2 nm 方波）梯形会高报 2.22 倍，
已单独固化为文档行为；hero 估计把误差压到梯形误差的 1/10 以内。

##### 17.7.54.5 验证与限制

`cargo test --offline -p prism_render_material --lib --jobs 1` → **1101 passed / 0 failed**
（1084 原有 + `text/unit/spectral.rs` 17 项）。过程中重构 `airy()` 时一度把透射率写成 `1 - R`，
使闭合路径从 `[0,0,0]` 变成 `[1,1,1]`，被原有 `closed_paths_and_total_internal_reflection`
抓出后改正——这条既有测试正是为此存在。

限制：① 只有 CPU 路径，`prism_render_shading`/GPU lobe 未接光谱；② 材质 schema 无光谱创作参数
（只能由 `ThinFilm` + 折射率反推）；③ CIE 表在离线环境取自标准 5 nm 制表，用 `∫x̄ = ∫ȳ = ∫z̄`
自洽性、380/550/700 nm 检查点与 D65 矩阵交叉验证，**未经在线源比对**；④ 确定性积分受 5 nm 网格
限制，窄带特征须用 hero 估计。

#### 17.7.55 L16（二）：编辑器发布动作——门禁、导出与报告（2026-12-29）

L13 已经有发布门禁（`preview_for_publish` + 记录式校验），但编辑器里没有任何东西**触发**它，
门禁等于不可达。本轮把门禁接到面板动作上，并把"一次发布"定义成两份可审计的产物。

##### 17.7.55.1 一个前置修正是门禁可用的前提

面板原有的 `validate()` 调的是 `workbench.validate(...)`，它只返回报告、不在 workbench 里记录证据，
于是 `preview_for_publish` 永远回答 `ValidationMissing`——门禁写了但走不通。现在 `validate()`
改走 `validate_and_record(...)`（成功把报告克隆进面板状态；失败仍清空报告并存
`validation_error`，行为兼容既有 107 项测试）。这说明一个道理：**门禁与执行必须读同一份证据**，
否则"有门禁"只是错觉。

##### 17.7.55.2 动作、状态与产物

`MaterialLayerStackPanel` 新增 `set_publish_dir` / `publish_dir` / `publish()`，返回
`MaterialPublishOutcome::{Published { name, revision, dir, xml_bytes, manifest_bytes }, Blocked { rejection }, Failed { message }}`；
动作键 `material:publish`（工具栏 `Publish` 按钮，与 `Validate` 同行，不新增文本行以免破坏既有
点击命中测试）与 `material:publish:<dir>`（一次设定目录并发布）。

拒绝路径**一个字节都不写**，状态串逐字固定：

| 情形 | 状态 |
| --- | --- |
| 从未校验 | `publish blocked: validation missing (run validate first)` |
| 校验过期 | `publish blocked: validation stale (re-validate)` |
| 校验失败 | `publish blocked: validation FAILED rev <n> - rejection=validation_failed - codes: <...>` |
| 校验不完整 | `publish blocked: validation INCOMPLETE rev <n> - rejection=validation_incomplete - codes: ...` |
| preview 未准入 | `publish blocked: preview blocked rev <n> - rejection=preview_blocked - codes: ...` |
| 未配目录 | `publish failed: no publish directory configured (see set_publish_dir)` |
| I/O 失败 | `publish failed: <dir>: <io error>` |
| 成功 | `published <name> rev <n> -> <dir>` |

成功后写两份文件（文件名 stem 经净化，只保留 ASCII 字母数字与 `-_.`，无法逃出发布目录）：
`<stem>.xml`（来自 `export_xml()`，与 `material:save-xml` **逐字节相同**）与
`<stem>.publish.json`（`version`、`material`、`revision`、`validation_status`、`publish_verdict`、
`decision`、`program_hash`（u64 十进制**字符串**）、`layered_costs` 五项各带
`observation/value/budget/limit`、`xml_file`、`xml_bytes`、`manifest_file`）。写入走
`.<name>.tmp` → `rename`，任一失败即删两个临时文件，所以拒绝/失败不会留下半份产物（已文档化：
两次 rename 之间不是整体原子）。

发布**不改** revision、不清 dirty fence、不清已存校验（与 `save_xml` 刻意不同）：发布是读动作。

##### 17.7.55.3 测试与限制

`material_panel_tests.rs` 新增 9 项（编辑 116 passed / 0 failed，基线 107 保持绿）：未校验/动作路径
都拒绝且目录为空、revision 不变；成功路径两文件、XML 与自身导出逐字节相同、manifest 各键与
`preview.report` 对照一致、`program_hash` 与 `program.hash().get()` 一致；编辑后拒绝 stale 且文件
内容不变、重新校验 rev 1 后覆盖写；校验 failed 状态含 `FAILED`/rev/`rejection=validation_failed`
与全部 issue code；目录不存在与"目标是普通文件"两种 I/O 失败都报错、不建目录、不留临时文件；
`material:publish:<dir>` 一次完成；按钮在 binding 里且有真实命中矩形；缺 provider 的 incomplete
拒绝含 `missing_provider`；自定义预算（`LayeredTransportNodes = 4096`）下 manifest 写
`budget = within_limit`、`limit = 4096`。manifest 用一个严格手写 JSON 读取器验证（拒尾随内容、
重复键、非法转义），而不是字符串包含——crate 没有 serde_json，也不为此加依赖。

限制：① `MaterialPublishOutcome` 仍是 crate 内可见（对外需要 `desktop_ui.rs` 加一行 `pub use`，
该文件当前有他人未提交改动，本轮不动）；② 两份文件各自 temp+rename，不是目录级原子；
③ 面板自证优先：校验**运行出错**时面板清空报告，publish 会报 `validation missing`（方向安全）；
④ 无异步 I/O、无发布撤销、未做 GPU 侧发布（材质仍是纯 CPU 导出）；
⑤ clippy 门禁仍被依赖 crate `prism_render_shading` 的既有 lint 阻塞（与本轮无关）。

#### 17.7.56 L17：分层传输的光谱薄膜模式（2026-12-29）

L15 把薄膜干涉送进了实时分层路径，但每个膜界面只在 650/550/450 三个中心波长求一次 Airy
响应，色散被折进三个通道中心；L16 补上了 CIE 1931 光谱积分，却只活在 CPU 侧的参考实现里。
本段把**同一套光谱采样搬进实时分层传输**：CPU 评估器与生成的 `WGSL` 共享同一组烘焙波长、
同一组烘焙权重、同一套 Airy 求值，研究/离线对拍与实时渲染从此用同一个膜模型。

##### 17.7.56.1 采样器：等能量分位、有符号权重、逐通道归一

`pkg/prism_render_material/src/spectral.rs` 新增固定采样器（无抖动、无种子，因此 CPU 与
`WGSL` 可以逐位共享）：

| 项 | 锚点 | 内容 |
|---|---|---|
| 采样数 | `spectral.rs:680` | `SPECTRAL_FILM_SAMPLE_COUNT = 4` |
| 波长 | `spectral.rs:696` | `[513.6374, 545.77795, 572.97986, 609.2595]` nm |
| 权重 | `spectral.rs:717` | `[channel][sample]`，每通道和恰为 1（见下） |
| 生成器 | `spectral.rs:732` | `spectral_film_bake::<N>()` |
| 求值 | `spectral.rs:774` | `spectral_film_channels` = Σ `wᵢ · film_response_at(λᵢ)`，再 clamp `[0,1]` |
| 模式 | `spectral.rs:834` | `FilmSpectrum { ThreeChannel（默认）, Spectral }` |

采样点取 `y_bar` CDF 的等**能量**中点分位 `wavelength_from_cdf((i + 0.5) / N)`，而不是等波长
分段：视觉亮度意义上的每一层能量各有一个代表波长。代价是四个样本全落在 514–610 nm，
红蓝两端只能靠**有符号权重外推**（`R [-0.3519, -0.0744, 0.2989, 1.1274]`、
`G [0.4237, 0.3468, 0.2370, -0.0074]`、`B [-0.0642, 0.4328, 0.3920, 0.2394]`）。权重由
`hero_weight(λᵢ)/N` 经 `xyz_to_linear_srgb` 转到线性 sRGB，再按理想漫反射白
（`PERFECT_DIFFUSE_WHITE_LINEAR_SRGB`）标定，最后逐通道除以本通道权重和，因此
“每个波长都反射 1”必定重构出 `[1,1,1]`（测试实测误差 0，容差 1e-4）。

常量与生成器由 `spectral_film_bake_reproduces_the_shared_constants`（`text/unit/spectral.rs:683`）
用 `to_bits()` 钉成位相等——常量就是生成器的输出，不是另抄的一份。

在能量上，`spectral_film_channels` 先把 R 与 T 各自 clamp。因为逐波长 `R + T = 1` 且两条通道
共用同一组权重，逐通道也是 `R + T = 1`；clamp 只会把“一侧 >1、另一侧 <0”同时推回 `(1, 0)`
或 `(0, 1)`，和仍为 1，所以实时传输依赖的能量假设没有被破坏。测试
`spectral_film_sampler_conserves_energy` 断言 clamp 前 `|R + T - 1| ≤ 2e-4`。

##### 17.7.56.2 CPU 评估器：孪生入口 + 默认不变

`pkg/prism_render_shading/src/layered.rs` 的 `CompiledLayeredResponse` 新增
`spectrum: FilmSpectrum`（`:298`，默认 `ThreeChannel` 于 `:614`），访问器 `film_spectrum()`
（`:623`）与 `with_film_spectrum()`（`:637`）。四个求值点做成 `_spectrum` 孪生、原签名保留
一行转发：`map_interface_spectrum`（`:1626`）、`film_beam_spectrum`（`:1712`）、
`interface_branch_weight_spectrum`（`:2064`）、
`interface_reflection_beam_anisotropic_spectrum`（`:2255`）。因此全部历史测试零改动，
三通道数值不受影响。

##### 17.7.56.3 生成器与 WGSL：每 body 一组常量，四次 unroll

`directional_codegen.rs:166` 新增 `DirectionalCodegenOptions { film_spectrum }`，配
`compile_directional_optical_response_body_with`（`:182`）与
`compile_bound_directional_response_body_with`（`:203`），旧入口以 `default()` 转发。
`directional_codegen/transport.rs` 里 `DagEmitter` 通过 `map_helper`（`:486`）/
`weight_helper`（`:495`）/`film_extra`（`:507`）按模式选 helper 名与额外实参；
`emit_spectral_film_registers`（`:1104`）在每个 body 里只发一次
`layer_film_wl/wr/wg/wb` 四个常量向量，`emit_film_fresnel`（`:1136`）在光谱分支改调
`prism_layer_film_reflectance_spectral`。

`native_layered_primitives.wgsl:301-392` 的运行时侧：`prism_layer_film_at`（单波长，镜像
`film_response_at` 的 Closed/TIR/退化分支）、`prism_layer_film_airy`、
`prism_layer_film_spectral`（4 次 unroll + `dot` + clamp）、
`prism_layer_film_reflectance_spectral`、`prism_layer_film_beam_spectral`、
`prism_layer_map_interface_film_spectral`、`prism_layer_branch_weight_film_spectral`。
反射瓣由标量 Fresnel 换成 vec3 薄膜反射，与 L15 的接法一致。

##### 17.7.56.4 体积与预算

| 层数 | 三通道 transport | 光谱 transport | 三通道 bound | 光谱 bound |
|---|---|---|---|---|
| 2 | 19777 | 20977 | 30558 | 31758 |
| 3 | 26937 | 28592 | 41648 | 43303 |
| 4 | 34033 | 36143 | 52671 | **54781** |

最坏 54781 B，距 64 KiB 上限余 10755 B，因此 4 个采样可以保留（试过 N=6/8，误差反而更差，
已弃用）。光谱模式相对三通道多 6–7% 源码；`coarse` 与 `strong` 膜字节相同（界面数相同）。

##### 17.7.56.5 验证证据与模式意义

- **naga 30 矩阵** `spectral_filmed_stacks_validate_and_stay_inside_the_budget`
  （`directional_codegen/tests.rs:2535`）：2 片膜（1.38/180 与 2.35/700）× 3 个层数 ×
  2 个模式 × {static, bound} = 24 次 `parse_str` + `Validator::validate` 全过；并断言默认体
  不含 `_spectral`/`layer_film_wl`、光谱体恰好一次 `layer_film_wl=vec4<f32>(…)`。
- **默认路径不变**：既有 `film_free_stacks_keep_their_recorded_source_bytes` 逐字节通过，
  另有 filmed 默认字节 pin。
- **CPU/WGSL 算术镜像** `spectral_film_mirror_matches_the_cpu_sampler_and_separates_from_three_channels`
  （`tests.rs:2476`）覆盖 105 个（膜 × cos × 折射率对）组合，`mirror_error = 3.725e-9`。
- **GPU 对拍** `physical_gpu_spectral_filmed_layers_match_cpu_sampler`
  （`lighting_gpu_directional.rs:2729`，119 s）：4 个 case（2 片膜 × static/bound），
  `max_abs = 0.001858`、`max_rel = 0.000583`，阈值 0.003 内；同一次运行里的三通道对照与
  CPU 逐值一致。
- **既有三通道端到端**：`physical_gpu_filmed_layers_match_cpu_interference_response` 重跑
  235 s 仍 12/12 通过（`max_abs = 0.003877`）。
- **模式确实不同**：强色散膜 `(2.35, 700 nm)`、`cos = 1` 时 WGSL 算术层最大通道差 **0.4168**
  （断言 >0.1）；GPU direct lane 上 coarse 0.0245、strong 2.4950；对 95 点参考积分，
  strong 膜光谱误差 0.052，而三通道路径 0.245——这正是本模式存在的理由。

##### 17.7.56.6 仍未完成

① 蓝端是有符号外推：4 个样本全在 514–610 nm，光谱 RGB 可越出 `[0,1]`，两侧都在 clamp，
严格能量守恒只在 clamp 前成立（2e-4 内）；根治需要按 `y_bar` 分组并在端点补采样，代价是
更高采样数与更差的权条件数（N=6/8 实测误差 0.22/2.06，已弃用）。
② 成本：光谱模式每界面 4 次标量 Airy（三通道是 1 次矢量），源码 +6–7%，**未做运行期性能测量**。
③ ~~`FilmSpectrum` 只到 `prism_render_shading` 与 codegen 选项，尚未进入资产格式、作者参数与
编辑器面板~~（**已由 L21 关闭**：`LayerStack.film_spectrum`、XML `film_spectrum="spectral"`、
`MaterialArtifact.film_spectrum`、编辑器 `material:spectral:*` 已落地，见 §17.7.60）；
④ 4 层 bound 光谱 54781 B 距上限仅 10755 B：将来提高采样数或为每界面写真名而不复用寄存器
会超限，该约束已被测试钉住。
⑤ 全反射（TIR）分支在 `WGSL` 里直接返回 `(1,0)`，与三通道共用代码路径，未单独为 `film_tir`
栈跑光谱 GPU 用例。

#### 17.7.57 L18：状态图驱动分层参数（2026-12-29）

L14 交付了可回放的状态图（湿/雪/冰/氧化/污染/温度/划痕/磨损/损伤），但它当时只是一个可序列化、
可插值、可 diff 的数据结构：没有任何东西消费它。本段把它接到作者侧的分层材质上，形成
“环境状态 → 层参数”的显式绑定，使汽车漆的雨痕、雪覆盖的粗糙度变化、金属的氧化进展这类
状态驱动的外观不再靠手工改参数。

##### 17.7.57.1 绑定模型与拒绝语义

新模块 `pkg/prism_render_material_authoring/src/state_binding.rs`：

| 项 | 锚点 | 内容 |
|---|---|---|
| 上限 | `:91` | `MAX_STATE_BINDINGS = 64` |
| XML 上限 | `:109` | `MAX_STATE_BINDINGS_XML_BYTES = 1_048_576` |
| 元素 | `:94`/`:97` | `<prism_state_bindings version="1">` / `<prism_state_binding …>` |
| 绑定 | `:122` | `StateBinding { kind, layer, parameter, range }`，`new` 于 `:151` |
| 解析 | `:225` | `resolve(value)`：按 kind 的 `range()` 夹紧 → 归一化比例 → 映射到绑定区间 |
| 集合 | `:248` | `StateBindingSet`：`push`/`remove`/`iter`/`content_hash`/`values_for`/`apply` |
| 采样 | `:626` | `sample_and_apply(stack, graph, bindings, time_ms)` |
| 错误 | `:775` | `StateBindingError`，稳定 `code()` 于 `:866` |

绑定只接受**静态标量**参数，这是刻意的 fail-closed：动态参数（如 `InterfaceRoughness`）在发布后会被
运行时 override 覆盖，烘焙期绑定会被静默遮蔽，因此 `new()` 依次拒绝非标量（`NonScalarParameter`）
与动态参数（`DynamicParameter`），而不是“接受但忽略”。可绑定集合因此恰好是
 anisotropy / rotation / film_ior / film_thickness 四个静态标量；区间必须落在 descriptor 范围内、
有限且非反序，允许 `min == max`（在状态契约下钉死一个常量）。

`apply` 是纯函数：克隆输入栈、逐项 `set_parameter`，层索引过期报 `MissingLayer`（不跳过），
`set_parameter` 的拒绝映射为 `RejectedValue`（不吞错）；失败时克隆被丢弃，输入栈逐字节不变。
`content_hash` 是 FNV-1a，编码按 `(layer, parameter)` 规范序，因此与 push 顺序无关、与浮点“看起来
相等”无关（1.0 与 1.0+ε 不同），`PartialEq` 也按集合语义实现，与哈希身份一致。

##### 17.7.57.2 文档形态与不可信输入

```xml
<materialx>
  <prism_state_bindings version="1">
    <prism_state_binding kind="wetness" layer="0" max="200" min="0" parameter="film_thickness" />
  </prism_state_bindings>
</materialx>
```

属性按 `BTreeMap` 字典序写出（`max` 在 `min` 之前），`to_document_element()` 的元素可直接并入既有
`Document`（测试断言与 `to_xml()` 字节等价）。`from_xml` 把入参当不可信输入：先按 `len()` 做 1 MiB
上限（常数时间）再解析，随后拒绝未知属性、缺版本或版本不符、缺/多 set 元素、未知 kind 与参数名、
重复目标、非数字 layer/区间、越界区间；子元素数量在解码前先封顶。

##### 17.7.57.3 测试与限制

`tests/state_binding.rs` 25 项：映射（湿→各向异性/薄膜厚度、端点饱和、温度用自身区间、
相等上下界）、XML（9 种 kind 全覆盖、文档形态、嵌入既有材质文档、未知名与畸形结构、区间往返、
缺/多/重复元素、字节与条数上限）、集合（哈希顺序无关且对每个字段敏感、重复目标、动态参数、
非标量、非有限与反序、超出 descriptor）、应用（纯函数且只改被绑参数、过期层索引、
`sample_and_apply` 跟随图采样、增删与访问器、`values_for` 每绑定一条）、以及 1200 例固定种子
变异 fuzz（`catch_unwind`，对每个 `Ok` 再断言 ≤64 条、往返一致、hash 稳定、目标唯一）。

验证：`-p prism_render_material_authoring --lib --tests` **243 passed / 0 failed**（18 个二进制，
基线 218 保持绿）。磁盘 2382 → 2747 MiB。

限制：① 动态参数不能绑定（需要先决定“烘焙值 + 运行时 override 谁优先”的产品语义，属下一轮）；
② ~~绑定只写作者文档，尚未进入运行时资产与编辑器面板，也没有时间轴驱动~~（**编辑器与时间轴已由
L19 关闭**：`material:state:time|:time-up|:time-down|:add|:clear`、`sample_and_apply`、绑定行与
`state:` 状态行；**仍开放的只有“进入运行时资产/发布产物”这一半**，见 §17.7.63）；
③ 状态值是外部给定或按时间插值，没有物理模拟（雨/雪/氧化进程仍是作者或游戏逻辑的事）；
④ 一个参数只能有一个绑定，没有多状态混合（如“湿 + 冻”分别作用不同参数是支持的，作用同一参数不行）。

#### 17.7.58 L19：状态绑定作用于动态参数与编辑器时间轴（2026-12-29）

L18 的状态绑定是 fail-closed 的：动态参数一律拒绝，理由是“发布后会被 runtime override 静默遮蔽”。
但汽车漆的雨痕恰恰要作用在接口粗糙度上，而它是动态参数。本轮把这条硬拒绝换成**显式优先级**，
并把状态时间轴搬进编辑器材质面板，让“环境状态改变外观”这件事在编辑器里可见、可调、可撤销。

##### 17.7.58.1 优先级取代硬拒绝

| 项 | 锚点 | 内容 |
|---|---|---|
| 枚举 | `state_binding.rs:143` | `StateBindingPrecedence { BakeOnly, RuntimeOverrideWins }`，`ALL`(:155)、`as_str`(:159)、`tag`(:167)、`from_xml_value`(:180) |
| 构造 | `:251` | `new_with_precedence(kind, layer, parameter, range, precedence)`；`new`(:226) 仍是 `BakeOnly` |
| 判定 | `:330` | `is_shadowable()` = `RuntimeOverrideWins` **且** 参数是动态的 |
| 报告 | `:490` | `runtime_override_targets() -> Vec<(usize, LayerParameter)>`，按 `(layer, parameter)` 规范序排序 |
| 哈希 | `:129` | `HASH_SCHEMA_VERSION = 2`，每绑定编码变为 `(kind tag, layer, 参数名, precedence tag, min bits, max bits)` |

语义分工很明确：**优先级只决定“烘焙值会不会被运行时覆盖”，不决定“参数能否承载标量”**。因此
非标量检查、区间有限性、descriptor 范围检查在两个优先级下完全一致；`BakeOnly` 命中动态参数报
`DynamicParameter`，`RuntimeOverrideWins` 接受它并把关系暴露给调用方，而不是让作者在
“值为什么没生效”里猜。对静态参数声明 `RuntimeOverrideWins` 是空操作而非可遮蔽（静态参数没有
override 槽），`is_shadowable()` 因此同时要求两个条件，避免面板显示假的“可能被覆盖”警告。

XML 只在非默认时写出属性（`precedence="runtime_override_wins"`），缺省解码为 `BakeOnly`，
所以 L18 的既有文档与既有 XML pin 测试逐字节不变；属性存在但为空串或未知拼写是畸形文档，
不是“未声明优先级”。

##### 17.7.58.2 编辑器时间轴与绑定行

`pkg/prism_editor_app/src/desktop_ui/material_panel.rs`：

| 项 | 锚点 | 内容 |
|---|---|---|
| 动作键 | `:82-86` | `material:state:time` / `:time-up` / `:time-down` / `:add` / `:clear` |
| 步长 | `:88` | `STATE_TIME_STEP_MS = 100`；游标上限 `STATE_TIME_MAX_MS = 3_600_000`(:91) |
| 演示区间 | `:94` | `STATE_BINDING_ROUGHNESS_RANGE = (0.0, 1.0)`（干燥 → 积水） |
| 面板字段 | `:115-117` | `state_graph: Option<MaterialStateGraph>`、`state_bindings: StateBindingSet`、`state_time_ms: u64` |
| 访问器 | `:258-278` | `state_time_ms`、`state_bindings`、`set_state_graph`、`state_graph_mut` |
| 摘要行 | `:940` | `state: t=<ms>ms wetness=… snow=… (bindings: N)`，未配置图时 `state: unconfigured (bindings: N)` |
| 绑定行 | `:961` | `state binding {kind} -> layer {id} {parameter} [{min}, {max}]`，可遮蔽时追加 ` (runtime override may win)`；层索引失效显示 `<missing #k>` 而不是静默丢弃 |
| 时间驱动 | `:991`/`:1009` | `step_state_time` / `set_state_time`：`sample_and_apply` 后**只把真正变化**的参数写回 workbench |

关键设计：时间推进不是“覆盖一份副本”，而是经 workbench 的 `set_parameter` 写入真实编辑流——
因此它是可撤销的、会把栈标脏、会推进 revision，预览与手改走同一条路径；采样值与当前值相同的
参数被跳过，避免一次无变化的步进凭空造出一个 revision。`material:state:add` 把当前选中层的
接口粗糙度绑到 wetness 并显式声明 `RuntimeOverrideWins`（因为是动态参数），面板在同一行里
写清“发布后的 override 仍可能赢”；面板未配置状态图、未选中层、选中层已被删除三种情况都以
状态行拒绝而不 panic。清空绑定只停止后续驱动，已写入的采样值留在栈里（回退历史由 undo 负责）。

##### 17.7.58.3 测试与验证

authoring `tests/state_binding.rs` 新增 6 项（`:1212` `runtime_override_wins_accepts_dynamic_roughness`、
`:1244` `bake_only_still_rejects_dynamic_roughness`、`:1290` `runtime_override_targets_reports_only_shadowable_sorted`、
`:1361` `precedence_round_trips_through_xml`、`:1413` `content_hash_is_sensitive_to_precedence`、
`:1450` `unknown_precedence_value_is_a_malformed_document`），该文件共 31 项；
`-p prism_render_material_authoring --lib --tests` **249 passed / 0 failed**（18 个二进制）。

编辑器 `material_panel_tests.rs` 新增 5 项（`:1717` 摘要与绑定行文本及五个动作键、`:1759` 时间步进真的
驱动被绑参数、`:1844` 绑定增删往返、`:1896` 缺图与缺选择时拒绝、`:1937` 层被删除后拒绝）；
`-p prism_editor_app --lib` **121 passed / 0 failed**（面板过滤 35 项）。

落地方式：这两部分代码随本轮工作树被同仓另一次大规模 foundational port 提交
（`8b513900e6` 含 authoring 侧、`10691b605c` 含编辑器侧）一并入库，因此没有单独的 L19 commit；
本轮只补文档与验证记录，代码以当前 HEAD 为准并已复跑上述两条测试命令确认全绿。

限制：① 绑定仍以**层索引**定位，重排/删除层会让绑定指向错误的层（面板会显示 `<missing #k>`，
但不会自动重映射），需要后续改成按层身份绑定；② 面板只有一个演示绑定（wetness → roughness），
没有通用绑定编辑器，也没有状态关键帧编辑；③ 时间轴每一步都走一次 `set_parameter`，
长刻度拖动会造出大量编辑历史，缺少“拖动预览、松手提交”的两段式交互；
④ `RuntimeOverrideWins` 只在文档与面板里表达优先级，运行时覆盖路径本身尚未读取这个声明。

#### 17.7.59 L20：接口双尺度 glint 反射瓣（2026-12-29）

划痕、汽车漆金属片、拉丝金属和雪面在真实相机下表现为“基底宽瓣 + 少量极窄闪烁瓣”的**双尺度**
分布。只调粗糙度是把两者压成一瓣，等于用平均亮度冒充闪烁。本轮在接口层面加一个
**确定性的两瓣混合**：一部分微表面按 `alpha * scale` 收窄，另一部分保持原粗糙度，两者按
`density` 做凸组合；不引入随机数与逐像素状态，因此 CPU 参考与生成 shader 可以对拍。

##### 17.7.59.1 光学 IR 与恒等语义

| 项 | 锚点 | 内容 |
|---|---|---|
| 类型 | `optical.rs:564` | `InterfaceGlint { scale, density }`，`scale ∈ [0.01, 1.0]`、`density ∈ [0, 1]`，`IDENTITY { scale: 1.0, density: 0.0 }` |
| 校验 | `:577` | `InterfaceGlint::new` — 非有限 → `NonFinite`，越界 → `OutsideUnitInterval` |
| 恒等 | `:591` | `is_identity()` = `density == 0.0 \|\| scale == 1.0`：`density` 为 0 时所有瓣都走基瓣，`scale` 为 1 时不收窄任何东西 |
| 查询 | `:805`/`:1039` | `OpticalProgram::interface_glint` / `OpticalGraph::interface_glint` |
| 构造 | `:1310`/`:1326`/`:1387` | `glint_interface` / `glint_rough_interface` / `layered_rough_interface(.., glint)` |
| 哈希 | `:2137` | 仅在非恒等时写标记 `0xF5` 与两个字段，故**无 glint 的程序哈希与字节完全不变** |

glint 只能挂在 rough-capable 接口上（平滑接口没有微观瓣可混合，`InvalidValueReason` 拒绝），
并且和薄膜、各向异性可以叠加：三者分别占据“瓣宽/瓣形/瓣内光谱”三个维度，互不改写对方的字。

##### 17.7.59.2 参考求值器：采样分层 + 共享积分用等效粗糙度

`pkg/prism_render_shading/src/layered.rs`：

| 项 | 锚点 | 内容 |
|---|---|---|
| 采样 | `InterfaceGlintGgx::sampled_roughness`(:2389) | 第 `index`/`count` 个瓣的中点在 `density` 之下就走窄瓣 `sqrt(alpha * scale)`，否则走原瓣 |
| 分层门 | `samples_glint`(:2404) | `((index + 0.5) / count) < density`，是 `(index, count, density)` 的纯函数 |
| 混合 | `ndf`(:2415)/`smith_g2`(:2420)/`lobe_product`(:2429) | `(1 - d) * f(base_alpha) + d * f(glint_alpha)`，凸组合而不是相加 |
| 等效粗糙度 | `equivalent_isotropic_roughness`(:2441) | `sqrt((1 - d) * base_alpha + d * glint_alpha)` |
| 权重 | `branch_weight_roughness`(:2233) | 与各向异性同样处理：共享能量积分（分支权重、内部返回、多次散射增益）用**等效粗糖度** |

这里的分工是本轮最重要的物理约定：**瓣选择决定“这次采样落在哪里”，等效粗糙度决定“这次界面
传输多少能量”**。把两者混为一谈，会让同一个界面在不同分支上传输出不同的能量——这正是下面
GPU 对拍抓到的缺陷。

##### 17.7.59.3 生成器与 WGSL

`pkg/prism_render_material/src/directional_codegen/transport.rs`：

| 项 | 锚点 | 内容 |
|---|---|---|
| 收窄寄存器 | `:449` | `layer_ga = max(layer_ma * scale, 1e-4)`、`layer_gd = layer_ga² - 1`、`layer_gf = sqrt(layer_ga)`、`layer_gr = sqrt((1 - d) * layer_ma + d * layer_ga)` |
| 逐分支门 | `:781`/`:1006` 附近 | view 与 light 各一条 `layer_gt`/`layer_l_gt`，再用 `select` 取该分支的 `layer_sm`（瓣参数）与各向异性轴长 |
| 混合瓣 | `:1420` | `emit_glint_reflection_lobe`：两层子瓣共用同一半程向量与同一次 Fresnel（薄膜或标量），只把 `D * G` 按 `(1 - d)`/`d` 加权 |
| 权重 | `:833`/`:1092` | 分支权重传 `layer_gr`（混合等效粗糙度），不传逐分支子瓣宽度 |

只有非恒等的 glint 才发射上述代码，且 glint-free 与恒等 glint 的静态/绑定源码被 pin 测试逐字节
对齐到无 glint 参考，`layer_gd/layer_gt/layer_rgr/layer_sfr` 这些寄存器一个都不许出现。

##### 17.7.59.4 作者参数与编辑器

| 项 | 锚点 | 内容 |
|---|---|---|
| 参数 | `layer_stack.rs:263-267` | `LayerParameter::GlintDensity`（`0.0..=1.0`）、`LayerParameter::GlintScale`（`0.01..=1.0`），`ALL` 增至 14 |
| 元数据 | `:458-478` | 两者 `float / Unitless / NonColor`、`dynamic: false / affects_permutation: true / STATIC_INVALIDATION`——混合形状烘进发射的子瓣，改值必须重建程序 |
| 降级 | `:712-718` | `LayerSpec::glint()`：`density == 0` → `None`，否则 `InterfaceGlint::new` |
| 编辑器 | `material_panel.rs:1895` | 短名 `glint_density → glint_d`、`glint_scale → glint_s`，动作键 `material:layer:{id}:param:glint_density\|glint_scale` 由 `LayerParameter::ALL` 自动生成 |

##### 17.7.59.5 测试与验证

| 命令 | 结果 |
|---|---|
| `cargo test -p prism_render_material --lib` | **1117 passed / 0 failed**（基线 1110，+7） |
| `cargo test -p prism_render_shading --lib layered` | **65 passed / 0 failed**（基线 60，+5） |
| `cargo test -p prism_render_material_authoring --lib --tests` | **251 passed / 0 failed**（18 个二进制；`layer_stack` 21 → 23） |
| `cargo test -p prism_editor_app --lib` | **121 passed / 0 failed** |

证据：`directional_codegen/tests.rs:1924` 钉住恒等 glint 与无 glint 的哈希/静态/绑定**逐字节相同**；
`:1973` 用 2/3 层 × 6 组 `(density, scale)` × 纯/各向异性/薄膜共 36 组栈跑 naga 30 静态与绑定
两条路径，断言每种寄存器恰好出现 `layers` 次、`select(layer_md` 出现 `2 * layers` 次、两种体积
都 `< 64 KiB` 且大括号配平；`:2073` 校验混合瓣仍满足标准 GGX 归一化；`optical.rs:3183`/`:3283`
覆盖哈希标记与拒绝路径；shading `layered/tests.rs:2233` 在 `density × scale` 网格上做半球积分，
`glint_mixture_matches_the_reference_lobe_product`(:2327) 对齐两瓣混合的 `D * G`；authoring
`tests/layer_stack.rs:2574`/`:2660` 覆盖 XML 往返、越界拒绝，以及“恒等 glint 不改变 program hash”。

GPU 对拍 `physical_gpu_glinted_layers_match_cpu_across_density_and_scale`
（`pkg/prism_render_app/text/unit/lighting_gpu_directional.rs:1208`）在这一轮**暴露了上面的权重缺陷**：
首跑 `glint_d0.5_s0.5_boundfalse` 的 lane 0 出现 `GPU 1.2732395 / CPU 1.3583211`（差 6%），原因是
view/light 两侧的分支权重按逐分支子瓣取了 `layer_sfr = select(layer_fr, layer_gf, layer_gt)`，
8 个分支里 4 个走窄瓣，导致同一界面在不同分支上按不同能量传输。改成 `layer_gr` 之后
material 侧 1117 项仍全绿。**该 GPU 用例最终跑到了数值阶段，但没有随修正转绿**：把 `density` 置 0 的
glint-free 极限两侧完全一致（证明分层机器本身没问题），任何非零 `density` 却仍偏离约 6%
（同一条 lane 数字不变）；进一步把 `layer_gr` 写死成 `0.123456` 的探针令 GPU 数值逐位不变，
说明这条 lane 读的不是分支权重，剩余嫌疑落在仍消费作者粗糙度的共享 Smith/NDF 积分
（`transport.rs:1231` 的 `layer_ac = clamp(layer_fr, 0, 1)`）与混合瓣共享的 Fresnel 上。
因此该用例以 `#[ignore]` 保留（测试体里写着实测数字与线索），本轮把它如实记为“未通过”，
而不是“未跑”。

##### 17.7.59.6 已知限制

① glint 是静态元数据，没有运行时覆盖槽（改变混合形状要重建程序变体）；
② 逐分支子瓣不携带法线方差滤波，方差只作用于基瓣——强方差 + 强 glint 的远距离闪烁未被抑制；
③ 共享能量积分用等效各向同性粗糙度，故强各向异性 + 强 glint 组合下分支权重略偏（与各向异性
既有的近似一致，属于同一取舍）；
④ GPU 数值对拍：一度实测相差约 6%（`glint_d0.5_s0.5_boundfalse` lane 0 `GPU 1.2732395 / CPU
1.3583211`），**根因已修正**——`emit_glint_reflection_lobe` 与各向异性瓣把 WGSL 的
`select(f, t, cond)`（`cond` 为真取 `t`）用反了，`1e6` 回退值落在常规分支上，瓣被整体压成零，
只剩 `ROUGH_LIGHT[0] / pi = 1.2732395` 这一项。改用 `select(<lambda>, 1.0e6, cos <= 1e-6)` 后
`physical_gpu_glinted_layers_match_cpu_across_density_and_scale` 重新启用并通过，实测
`max_abs = 1.330e-3`、`max_rel = 6.62e-4`（响应上限 28.2），对 `ROUGH_RESPONSE_TOLERANCE = 3.0e-3`
留 2.3 倍余量（`7d4394e7bb` 修正、验证见 §8.82）。仍存的是 f32 求值顺序差，不是语义差；
⑤ 光谱模式与 glint 可以同时开启（薄膜走逐波长 Airy，glint 只改瓣宽），但没有专门的光谱 glint 用例。

#### 17.7.60 L21：薄膜光谱模式进入资产与作者层（2026-12-29）

L17 把分层薄膜的光谱采样做进了求值器与生成器，但那个开关只活在代码里：资产无法表达“这个材质
要光谱薄膜”，作者也无法在面板上切换，于是光谱路径实际上只有测试能用到。本轮把它做成
**作者可写、资产可带、报告可校验**的一等属性，同时保持历史文档逐字节不变。

##### 17.7.60.1 稳定标识与文档形态

| 项 | 锚点 | 内容 |
|---|---|---|
| 标识 | `spectral.rs:846` | `FilmSpectrum::as_str()` → `"three_channel"` / `"spectral"`；`from_tag`(:861) 未知拼写返回 `None` |
| 作者字段 | `layer_stack.rs:862` | `LayerStack::film_spectrum: FilmSpectrum`（默认 `ThreeChannel`），`film_spectrum()`(:933)、`set_film_spectrum()`(:945) |
| XML 写出 | `:1137` | 只有 `is_spectral()` 时才在 `<prism_layer_stack>` 上写 `film_spectrum="spectral"` |
| XML 读入 | `:1324` | 属性白名单放行 `film_spectrum`；未知取值 → `MalformedDocument`（reason 列出两个合法拼写），缺省即三通道 |

关键取舍：**默认值不落盘**。所以 L14 之前写出的层栈文档、以及所有 pin 测试的字节，都不因为新增
这个能力而改变；显式写 `three_channel` 也能读入，规范化后与默认文档逐字节相等。未知拼写不走
“静默降级到三通道”——那会让作者以为开着光谱、实际跑的是旧路径。

##### 17.7.60.2 从预演到发布的一致性

| 项 | 锚点 | 内容 |
|---|---|---|
| 预演 | `layer_stack.rs:1808` | `preview` 改用 `compile_bound_directional_response_body_with(.., DirectionalCodegenOptions { film_spectrum })`；`LayerStackPreview` 新增 `pub film_spectrum`(:2082)，阻塞态预演同样携带 |
| 资产 | `artifact.rs:310` | `MaterialArtifact.film_spectrum`，构建时取自层栈（无层栈则默认三通道） |
| 两条编译路径 | `artifact.rs:767`/`:837` | `compile_directional_optical_response_body_with` 与 `compile_bound_directional_response_body_with` 都传该模式 |
| 报告 | `compile_report/collect.rs:289` | `check_snapshot` 在 artifact 与预演的 `film_spectrum` 不一致时记 `InconsistentArtifact`，reason 明写 "artifact and layer stack preview disagree on the film spectrum mode" |
| 编辑流 | `session.rs:65`/`:471`、`layer_stack_workbench.rs:557` | `LayerStackEdit::SetFilmSpectrum` 经 `apply_edit` 走真实编辑流：标脏、推进 revision、进 undo/redo |

模式是**生成期属性而不是 IR 属性**：它不参与光学程序、`topology_hash` 或 `transport_cost`，
只改变生成的响应体。这保证了“同一份拓扑 + 两种求值模式”可以共存，也让报告能证明发布出去的源码
和记录里的模式是同一个。

##### 17.7.60.3 编辑器入口

`material_panel.rs`：动作键 `material:spectral:toggle`(:61)、`material:spectral:three-channel`(:63)、
`material:spectral:spectral`(:65)，面板新增一行 `spectral film: three-channel|spectral`(:1569)，
状态行输出 `spectral film: <mode> (revision N)`(:768)；`Action::SpectralToggle`/`Action::Spectral`
经 `toggle_film_spectrum`(:774)/`set_film_spectrum`(:762) 调 workbench，因此切换可撤销、会推进
revision、会把预览标脏，而不是只改一个 UI 标志。

##### 17.7.60.4 测试与验证

| 命令 | 结果 |
|---|---|
| `cargo test -p prism_render_material --lib` | **1124 passed / 0 failed**（基线 1117，+2，其余 +5 来自并行改动） |
| `cargo test -p prism_render_material_authoring --lib --tests` | **254 passed / 0 failed**（18 个二进制，+3） |
| `cargo test -p prism_editor_app --lib` | **122 passed / 0 failed**（+1） |

**数值证据**（`spectral.rs:877` `film_spectrum_selector_changes_the_number`，强色散薄膜 IOR 2.35 /
700 nm，最差通道 |spectral − three_channel|）：`cos=1.0` 反射率差 **0.24489447**、透射率差
**0.2448945**；`cos=0.6` **0.13896829 / 0.13896835**；`cos=0.3` **0.13412449 / 0.13412446**。
即两种模式不是“同一数字的两种写法”，而是在强色散膜上差到 20 个百分点以上。

字节证据：带一个强色散膜的 2 层栈，绑定响应体从三通道 **30464 B** 变为光谱 **31209 B**（+745 B），
`topology_hash` 与 `transport_cost` 不变（`layer_stack.rs:3241`）。报告一致性证据在
`tests/layer_stack_artifact.rs:838`：从带属性的文档构建 artifact 后 `Admitted` 且无
`InconsistentArtifact`，把 artifact 的字段篡改为三通道后立刻出现该诊断。

##### 17.7.60.5 已知限制

① 只覆盖 directional 与 bound 两条生成路径，非 directional 的 optical resolver 路径不含分层薄膜语义；
② 报告的检查覆盖“artifact 字段 vs 预演字段”，不追踪调用方塞进来的 `optical_response_source` 字节
是否真由该模式生成；③ 纯 procedural（无层栈）资产恒为三通道；④ 重复属性由 XML 解析器在更早阶段
以 `InvalidXml` 拒绝，未知取值才走 `MalformedDocument`；⑤ 面板显示用连字符 `three-channel`，文档与
`as_str()` 用下划线，二者有意不同（一个面向人、一个面向磁盘格式）。

#### 17.7.61 L22：状态绑定改按稳定层身份定位（2026-12-29）

§17.7.58 记下的限制①是“绑定按层索引定位，重排/删除层会让绑定指向错误的层”。这不是显示问题，
而是**物理错误**：删掉一层后，绑在它的雨痕驱动会静默作用到相邻层上，画面看起来仍然“有反应”，
只是反应出现在错的表面上。本轮给每层一个永不复用的身份，让绑定、编辑与文档都按身份寻址。

##### 17.7.61.1 层身份

| 项 | 锚点 | 内容 |
|---|---|---|
| 类型 | `layer_stack.rs:601` | `LayerIdentity(u64)`，`Display` → `L3`，`FromStr` 严格解析；`UNASSIGNED`(:605) 表示尚未插入栈的 `LayerSpec` |
| 分配 | `LayerStack.next_identity` | `insert_layer` 总发新身份、**永不复用**；溢出报 `LimitExceeded { limit: "layer_identities" }` |
| 访问 | `:1142`/`:1149`/`:1284` | `layer_index_of_identity`、`layer_by_identity`、`set_parameter_by_identity`，失败一律 `UnknownLayerIdentity { identity }`（Display `unknown layer identity L3`），**绝不**回退到位置 |
| 校验 | `validate()` | 未分配身份、重复身份都是 `MalformedDocument` |
| 位置变换 | `swap_layers`/`move_layer` | 只换位置、不改身份 |

`LayerStack` 的手写 `PartialEq` **不比较**身份分配器：它是记账高水位，不是作者态，否则一份内容
完全相同的文档会因为历史插入次数不同而比较不等。

##### 17.7.61.2 XML：只在身份与解析序不一致时写出

`<prism_layer>` 新增可选 `id="<u64>"`。旧文档没有该属性，读入时按解析顺序合成 `1..=n`；**写回时
只对“身份 ≠ 解析序 `index + 1`”的层写出 `id`**。于是：

- 从未重排过的文档（L14–L21 的所有 XML pin 与既有资产）往返**逐字节不变**；
- 一旦发生过交换/删除/重插，那些层就带上显式 `id`，语义差异在磁盘上可见，也不需要升版本号；
- `id="0"`、非数字、空串、`-1`、`1.5`、重复 `id`、未知属性全部 `MalformedDocument`。

身份高水位不落盘，解析后取 `max(身份) + 1` 继续分配。

##### 17.7.61.3 绑定：用版本号切分语义，而不是猜

旧文档里 `layer="1"` 究竟是“索引 1”还是“身份 L1”，**字面上无法区分**。任何“缺省当索引”的
猜测都会造成本任务要消灭的那类静默误绑，所以这里改成显式版本切分：

| 项 | 锚点 | 内容 |
|---|---|---|
| 版本 | `state_binding.rs:131` | `STATE_BINDINGS_VERSION = 2`（身份寻址） |
| 旧版 | `:137` | `STATE_BINDINGS_LEGACY_INDEX_VERSION = 1`（索引寻址），仅迁移入口接受 |
| 严格入口 | `:830` | `from_xml`/`from_document*` 遇 version 1 报 `malformed_document` 并指路迁移入口 |
| 迁移入口 | `:684` | `StateBindingSet::from_xml_with_legacy_indices(&LayerStack, …)`（含 `_document_` 变体）：version 1 按索引查栈换身份，越界 → `LegacyIndexOutsideStack { index, count }`（`code()` = `legacy_index_outside_stack`）；导出统一写 `version="2"` |
| 哈希 | `:156` | `HASH_SCHEMA_VERSION` **2 → 3**，编码 `hasher.u64(identity.get())`，排序键 `(identity, parameter)` |

**哈希值全部失效是预期后果**：身份从变长 usize 变成定宽 u64，语义也从“位置”变成“对象”，
旧摘要继续保留只会让“同一份文档”在两个版本里给出相同哈希、掩盖差异。重排后同一身份集合的
`content_hash` 不变，改一个身份则必然变化——这两条都有测试钉住。

##### 17.7.61.4 编辑器

面板绑定行改为 `state binding {kind} -> layer L2 (index 0) {parameter} [{min}, {max}]`，
层被删除后显示 `layer L2 (removed)`；`material:state:add` 绑定**选中层的身份**，`material:undo`/
`material:redo` 与选择仍按层 id 字符串传递，但绑定应用时按身份校验——因此“撤销掉一次插入”之后，
指向被撤销层的绑定会明确报错而不是落到相邻层。

##### 17.7.61.5 测试与验证

| 命令 | 结果 |
|---|---|
| `cargo test -p prism_render_material_authoring --lib --tests` | **263 passed / 0 failed**（18 个二进制，基线 254，+9） |
| `cargo test -p prism_editor_app --lib` | **123 passed / 0 failed**（基线 122） |
| `cargo test -p prism_render_material --lib` | **1124 passed / 0 failed**（未涉及该 crate，作回归） |

主回归（`tests/state_binding.rs`）：`reorder_keeps_bindings_on_their_layers`——交换两层后，coat 的
`film_thickness` 仍被驱动到 150.0、base 保持 0.0，移回原位后整栈相等；
`removed_layer_identity_is_rejected_instead_of_rebound`——删掉被绑层后 `apply` 报
`MissingLayer { layer, count }`，新插入的层拿到新身份且绑定继续失败，失败不改输入栈；
`insertion_does_not_move_existing_bindings`、`content_hash_follows_identity_not_position`、
`xml_round_trips_layer_identities`、`legacy_index_documents_migrate_through_the_stack`、
`binding_layer_attribute_is_strict`。层身份本身由 `tests/layer_stack.rs` 的
`layer_identities_are_monotonic_and_never_reused`、
`xml_writes_only_identities_that_differ_from_the_parse_order`、
`xml_layer_identity_attribute_is_strict` 三条覆盖，其中第一条明确断言“交换+移动不改身份、
删除后身份不复用、按已删除身份查询返回 `UnknownLayerIdentity`”。

##### 17.7.61.6 已知限制

① **undo/redo 会重置身份高水位**：编辑历史存的是文档，回退后按 `max(身份) + 1` 继续，因此
“只存在于被撤销编辑里的身份”可能被再次分配（插层 → 绑定 → undo → 再插，绑定会挂到新层上）。
要彻底消除需在 session 或 XML 里持久化高水位；② `LayerStackWorkbench` 仍以层 id 字符串做选择，
没有新增按身份的参数 API；③ 文档里没有“身份 → 名字”的历史表，改名不迁移绑定（绑定的是身份而非名字，
所以改名不影响绑定，但改名本身仍有既有的重名规则）。

#### 17.7.62 L23：AAA 材质预设库（2026-12-29）

前面十来个切片一直在补单项能力：薄膜、光谱、glint、各向异性、法线方差、绝对介质栈、状态绑定。
但“能力都在、却没人拼得出一块像样材质”是真实的可用性问题——作者要手写四五层、把 IOR 链对齐、
给每层挑对参数，才知道能出什么。本轮把这些能力拼成一组可复用、可验证的预设，并且坚持一个原则：
**预设不是第二种材质表示**。

##### 17.7.62.1 一个预设就是一个普通层栈

`MaterialPreset::build()` 只经公共作者 API 返回普通 [`LayerStack`]，因此预设构建出来的东西和手写
的栈完全同权：可编辑、可序列化、可预演、可撤销、可发布。`LayerStack::from_preset(preset)` 是同一条
路径的第二个入口（断言两者等价）。预设模块自己只加三样东西：

① 稳定目录：`MaterialPreset::{ALL, name, description}`，`name` 是稳定 tag，直接进编辑器动作键
`material:preset:{tag}` 与清单，改名即破坏性变更；
② 物理门禁：`MaterialPreset::check()` = `build()` + `check_layer_stack()`，重新推导绝对 IOR 链
（相邻界面 `eta_a == 上一层 eta_b`，相对容差 `1e-4`）、重跑每个膜的 0..=1 能量界、
并用 `LayerStack::to_medium_stack()` 真正重建绝对介质栈——所以“看起来合理”的参数链过不了门禁；
③ 机器可查的报告 `PresetReport`：报告里 film / glint / anisotropy / normal variance 的计数
**从 lowering 后的 `OpticalProgram` 元数据重新数**，不是读作者参数——预设写了但 lowering 静默丢掉的
参数会变成测试失败，而不是文档 bug。

##### 17.7.62.2 六个预设与它们真正用到的能力

| 预设 | 层数 | 实际能力（从 program 元数据数出） | 关键结构（自上而下） |
| --- | --- | --- | --- |
| `automotive_paint` | 4 | 2 薄膜 + 1 glint + 2 法线方差 | clearcoat 1.0→1.52 r0.03 膜1.38/180nm；base_coat 1.52→1.62 r0.22 glint d0.32 s0.30 吸收[0.35,0.05,0.04]；flake_layer 1.62→1.80 r0.38 nv0.12 膜1.62/420nm；substrate 1.80→1.44；光谱模式 |
| `brushed_metal` | 4 | 2 各向异性 + 2 法线方差 | clear_lacquer 1.0→1.52 r0.04；brush_coarse 1.52→1.58 r0.62 nv0.10 aniso0.85 rot0.55；brush_fine 1.58→1.66 r0.34 nv0.05 aniso0.65 rot0.55；substrate |
| `frosted_glass` | 3 | 吸收体 + 非真空外部介质 + 2 法线方差 | frost_surface 1.0→1.52 r0.85 nv0.45；glass_body 1.52→1.52 r0.06 吸收[0.42,0.10,1.10] 厚5e-3；substrate 1.52→1.0 与外部介质匹配；外部介质 (1.0,[0.008,0.004,0.002],0.02) |
| `car_paint_flakes` | 4 | 2 薄膜 + 1 glint + 2 法线方差 | 与 automotive_paint 同构但更强：clearcoat r0.02；base_coat r0.30 glint d0.72 s0.22；flake_layer 1.62→1.85 nv0.18 膜1.62/520nm |
| `skin_like` | 5 | 1 薄膜 + 4 法线方差 + 埋入吸收 | sebum_film 1.0→1.42 膜1.40/220nm；stratum_corneum 1.42→1.40；epidermis 1.40→1.36 吸收[8.0,3.5,2.2]；dermis 1.36→1.36 吸收[12.0,9.0,7.0] 厚1.5e-3；substrate |
| `snow` | 3 | 2 glint + 2 法线方差 | fresh_powder 1.0→1.31 r0.92 nv0.55 glint d0.45 s0.18 厚8e-3；wind_packed 1.31→1.35 r0.72 nv0.32 glint d0.12 s0.30 厚3e-2；substrate 1.35→1.31 |

全部预设共用 schema 4、graph `"material"` 与默认 `OpticalBudget`；承受预演的六个 bound 源码都 `< 64 KiB`
（最宽 63414 B，`frosted_glass` 最省）。

##### 17.7.62.3 一次预设装载就是一次可撤销编辑

`LayerStackEdit::ApplyPreset { preset }` 是唯一会同时改写全部层、基底、外部介质与薄膜模式的编辑，
但它仍走共享的校验路径：预设先在面板里 `build()` 成功、再交给 `AuthoringSession::apply_layer_stack`
整体替换，因此装载要么完整生效、要么完全不生效。`LayerStackWorkbench::load_preset()` 只是
`apply_edit(LayerStackEdit::preset(..))` 的薄封装，所以 revision 递增、redo 清空、撤销历史里
一步可回退、已记录的验证被标 stale——和手工替换完全一致。

##### 17.7.62.4 编辑器

面板底部新增一行 `preset: <六个 132px 按钮>`，动作键 `material:preset:{tag}`；装载成功时状态行
`loaded preset automotive_paint (4 layers, film spectral, revision 5)`，失败时 `error:` 开头且不 panic，
未知 tag 直接拒绝。这一行放在 `build()` 末尾是有意的：面板内容是底部锚定的，把预设行插到工具栏下方
会把第二层的 `coat:up` 按钮挤出 900 px 窗口的裁剪区，既有命中测试会连带失败。

##### 17.7.62.5 已知限制

① 预设只是程序内目录，没有外部清单/文件格式，也没有“用户自定义预设”的持久化；
② 预设的物理性靠门禁（IOR 链、能量界、介质栈重建）保证，没有与参考 PT 逐条对拍的整图证据；
③ `frosted_glass` 的玻璃体厚度是 5 mm 量级的吸收片，不是体积散射介质（~~各向同性散射仍未接入分层传输~~ 已由 L25 以单次散射近似接入，§17.7.64；预设本身未改）；
④ 预设没有版本/迁移机制：一旦参数或层级结构变化，旧清单里的 tag 仍能装载但语义会漂移。

#### 17.7.63 截至 L23 的能力与缺口总览（2026-12-31）

本节把 §17.7.1–§17.7.62 的切片、各切片自带的“仍未完成/限制”以及 §18 的历史裁决收敛成一页，逐条
标注**已关闭**或**仍开放**。凡与本节冲突的旧表述以本节为准；§18 的裁决由 §18.27 取代。

> **时点**：本节是 **L23 时点的快照**。之后的两项增量——分层介质单次散射（L25，§17.7.64）与编辑器
> 三视图（L25，§17.7.65）——已把下表“绝对介质栈”“发布门禁与编辑器”两行的开口收窄，最新裁决见
> §18.28。

##### 17.7.63.1 能力状态

| 能力 | 状态 | 落地证据 | 仍开放的部分 |
| --- | --- | --- | --- |
| 通用 DAG 循环式分层传输 | 完成（L14） | `transport.rs` 单一 `for` 循环 + 记忆化发射；2/3/4/5 层 transport 19861/27046/34146/41373 B；naga 30 深度×粗糙度×eta 矩阵 | 整段体仍随层数增长（5 层 62293 B）；CPU 计划仍按 8^N scope 展开 |
| 薄膜干涉（三通道） | 完成（L14/L15） | `ThinFilm`、WGSL Airy helper、作者 `film_ior`/`film_thickness`、编辑器行；GPU 对拍 12 次 `max_abs 3.877e-3` | 强色散膜的多次散射增益仍是标量；厚度为 0 时按“无膜”解析 |
| 光谱薄膜模式 | 完成（L17/L21） | 4 采样 baked（513.6–609.3 nm）；`FilmSpectrum` 进 `LayerStack`/XML/`MaterialArtifact`/编辑器；bound 4 层 54781 B | 蓝端有符号外推；未做运行期性能测量；无光谱 glint 用例 |
| 绝对介质栈 | 部分（L15；散射 L25） | `MediumStack` ↔ `LayerStack` 双向、N+1 记账、吸收解析极限；散射已接入单次散射近似（§17.7.64） | 角分布不守恒、多次散射高估；折射阴影、内部多次反射、与透明队列/GI 的边界语义 |
| 法线方差（specular AA） | 完成（L14） | 接口第 4 字 `normal_variance`，旧载荷恒等、ABI 不升 | 逐分支 glint 子瓣不带方差；介观划痕/织物尺度未接 |
| 各向异性接口瓣 | 完成（L14） | 第 5/6 字、`D_aniso`/Smith、CPU `InterfaceAnisotropyGgx` | 静态（无运行时覆盖）；能量积分仍各向同性；5 层全各向异性超 64 KiB（按设计不降质） |
| 双尺度 glint | 完成（L20） | 凸组合 `D*G`、逐分支子瓣、GPU 对拍 `max_abs 1.330e-3` | 静态；无方差；分层 fiber/绒面瓣未做 |
| 状态图与参数绑定 | 部分（L18/L19/L22） | 9 种状态、4096 key、64 绑定、1 MiB、`BakeOnly`/`RuntimeOverrideWins`、按 `LayerIdentity` 定位、编辑器时间轴 | 绑定与状态未进运行时资产/发布产物；损伤/剥落/微位移；网络同步；undo 重置身份高水位 |
| AAA 预设库 | 完成（L23） | 6 个预设 + IOR 链/能量界/介质栈重建门禁；最宽 bound 63414 B | 无外部清单与版本迁移；无预设级整图 PT 对拍 |
| 结构成本与预算 | 完成（L12） | 报告 v4、5 项分层成本、三态观测、`Rejected/Incomplete` 决策 | 成本是**结构计数**，不是实测算力 |
| 不可信输入硬化 | 完成（L12） | 1 MiB / 128 层 / 深度 32 + 2500 例 fuzz | 上限本身的可用性未做产品化配置 |
| 发布门禁与编辑器 | 完成（L13/L16；三视图 L25） | `preview_for_publish` 五态拒绝、`material:publish`、`<stem>.publish.json`、`material:view:*` 三视图（§17.7.65） | 非目录级原子；`MaterialPublishOutcome` 仍 crate 内；三视图只读 |
| 性能与跨后端门禁 | **未完成** | 仅 Apple M2/Metal 单适配器分位数 artifact | 预算 owner/阈值、D3D12/Vulkan、多适配器、主帧全链 readback golden、realtime↔PT 图像 parity、GI 硬件 parity |
| 时空采样与重建 | **未开始** | — | blue-noise/Sobol 按层预算、response history、reactive mask、闪烁/鬼影门禁 |
| GPU 驱动材质编译与调度 | **未开始** | — | archetype 聚类、变体预热/异步编译、PSO/显存/每帧上限、DDC |

##### 17.7.63.2 已关闭但旧章节仍写“未完成”的条目

| 旧表述 | 关闭它的切片 |
| --- | --- |
| §17.7.56.6 ③ `FilmSpectrum` 未进资产/作者/编辑器 | L21（§17.7.60） |
| §17.7.57 限制 ② 绑定未进编辑器、无时间轴 | L19（§17.7.58）；“进运行时资产”一半仍开放 |
| §17.7.59.6 ④ GPU glint 偏差 6% | `7d4394e7bb` 修正 `select` 臂取反，用例重新启用（§8.82） |
| §17.7.53.5 ① “下行界面恒光滑”仍部分开放；⑤ GPU 证据仍开放 | 未关闭 |

##### 17.7.63.3 文档本身的缺口（不影响代码结论，但影响可审计性）

1. `docs/prism_material_pipeline_refactor_verification_zh.md` 从 §8.4 起，§8.1–§8.3 是重构前的历史
   留白，没有内容可补；L22 与 L23 曾同为 §8.80，已把 L23 改为 §8.81（`720b0a7363`）。
2. 本文档 §18 从 18.20 直接跳到 18.26，**§18.21–§18.25 不存在**。这是历史断号，不伪造内容，只在
   §18.27 里显式记账。
3. §18 的裁决停在 2026-11-24，仍在把 L14–L23 已交付的能力（光谱/薄膜进资产与编辑器、状态绑定进
   编辑器、各向异性/glint/预设）列为缺口，因此 §18.27 以本节为准重写裁决。

#### 17.7.64 L25（一）：分层介质的单次散射近似（2026-12-31）

##### 17.7.64.1 IR 与能力档

介质节点原本只是纯吸收体：按 `exp(-sigma_a * d / cos)` 衰减、从不重发射。L25 引入**标量散射**
`MediumScattering { sigma_s, g }`（`pkg/prism_render_material/src/optical.rs:636`，含 `NONE`、
`new`、`isotropic`、`is_none`），并在宿主侧给出能力档 `MediumModel { AbsorptionOnly, SingleScatter }`
（`:700`，`of(Option<MediumScattering>)`），`OpticalGraph`/`OpticalProgram` 提供
`medium_scattering`/`medium_model`/`has_scattering`，builder 新增 `medium_with_scattering`（`medium`
转发 `None`）。

校验是编译期拒绝而不是静默近似：非有限 → `NonFinite`，负值 → `Negative`，`g != 0` →
`UnsupportedScatteringAnisotropy`。本版只有各向同性散射；`g` 仍写入哈希，使未来的各向异性模型
不可能静默复用今天的程序 hash。

散射是**程序元数据**，不是运行时覆盖（每介质的参数字已经用满）。它只在 `sigma_s > 0` 时以标记
`0xF6 + sigma_s + g` 参与 `hash_program`，因此纯吸收程序保持逐字节、逐 hash 不变。

##### 17.7.64.2 能量模型与适用边界

逐通道吸收 + 标量散射，代码里只有一份实现（CPU `medium_collapse` 与 WGSL
`prism_layer_medium_beam(_twice)` 镜像同一式子）：

```text
sigma_t[c] = sigma_a[c] + sigma_s
tau[c]     = sigma_t[c] * thickness
T[c]       = exp(-tau[c] / cos)            # twice 时换 exp(-2 * tau / cos)
a[c]       = sigma_s / sigma_t[c]          # sigma_t <= 0 时取 0
out[c]     = T[c] + a[c] * (1 - T[c])  ==  1 - (sigma_a[c] / sigma_t[c]) * (1 - T[c])
```

- **它是什么**：单次散射 + **方向塌缩**。物理上的内散射会把 `a(1-T)` 送进 4π，这里按各向同性
  （Lambertian）等效因子把它并回直穿瓣。因此**能量守恒、角分布不守恒**，发射源码注释里显式写着
  `APPROXIMATION, not a random walk`。
- **精确退化的边界**：任一通道 `sigma_s == 0` → `a = 0` → 逐位等于旧的 `exp(-sigma_a d / cos)`；
  纯散射 `a = 1` → 恒等 1。
- **不适用的边界**：光学厚度大且反照率高（多次散射主导）时不成立——模型把每个内散射光子都记成
  “透射”，参考实现会让它继续散射或逃逸。实测 `tau = 5, a = 0.8`：模型 0.80135，参考透射 0.0365、
  总出射 0.32074，即**约 2.5 倍高估**。这是文档化的能力边界，不是精度承诺。

##### 17.7.64.3 实时发射与 WGSL

- codegen 为每个散射介质额外发射编译期常量 `let layer_sct{i} = <sigma_s>;`（静态与 bound 两条
  路径都发；散射是常量，不占参数 word、不占绑定）。
- `LayerInfo.scattering` 让 `map_helper`/`weight_helper` 按 `(film, spectral, scattering)` 分发到
  对应孪生函数；光学期块在有散射时用 `prism_layer_medium_beam(_twice)` 替换 Beer 项。
- `pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl` 新增 11 个孪生函数：
  `prism_layer_medium_beam`(:419)、`_twice`(:430)、`prism_layer_interface_beam_scatter`(:443)、
  `prism_layer_map_interface_scatter`(:455)，以及 film/spectral 各自的 `_scatter` 变体与
  `branch_weight*_scatter`。几何、折射与闭合 guard 全部委托旧函数，**只替换 Beer 项**，所以
  `sigma_s == 0` 时新路径逐位等于旧实现。
- 不新增寄存器、不新增绑定、不改变 64 KiB 源码预算；散射不进入覆盖率通道。

##### 17.7.64.4 作者侧与介质栈桥接

- `LayerSpec.medium_scattering` + `set_medium_scattering`/`medium_model`；
  `LayerStack::set_medium_scattering`/`medium_model`；`LayerStackPreview.medium_model`；
  `lower()` 改走 `medium_with_scattering`。
- `pkg/prism_render_material_authoring/src/medium_stack.rs` 删除了 `sigma_s > 0` 的硬拒绝：下行现在
  携带标量散射，错误类型收敛为 `AnisotropicScatteringUnsupported`/`InvalidScattering`，
  `LoweredMediumStack.medium_model` 暴露能力档，反向转换重建 `[sigma_s; 3]`。
- 彩色 `sigma_s` 在下行时折叠为通道均值（`(s0+s1+s2)/3`）：灰介质精确，非灰是记录在案的近似
  （IR 里的 `sigma_s` 本来就是标量）。
- `LayerParameter` 未新增变体（仍是 14 个），因此散射目前只能经编程 API 设置，不能经参数覆盖表
  或编辑器行驱动。

##### 17.7.64.5 证据

- **逐位不变**：`medium()`、`medium_with_scattering(Some(NONE))`、`Some(isotropic(0.0))` 三者的
  program hash 与源码全等——2/3/4 层 hash 为 `15020391633356239842` / `9603015295641688387` /
  `12329716152669460912`，transport 源码 19799 / 26953 / 34022 B；源码里不含 `layer_sct` /
  `prism_layer_medium_beam` / `*_scatter`。仓库既有的薄膜/无膜字节 pin 全部保持绿。
- **白炉**：`sigma_s ∈ {0.05, 0.5, 2, 32}` × `thickness ∈ {0.01, 0.3, 5}` × `cos ∈ {1, 0.5, 0.1}` ×
  `twice`，每通道 `|R + T - 1| < 1e-3`（实测 0），`tau` 最大 160。
- **参考对拍**（`SlabMedium`，20 000 walks，8 行网格）：低反照率 worst `|model - reference| =
  8.42e-3`；`a == 1` 时参考 `|total - 1| < 2e-2` 而模型精确 1.0；`a > 0.35` 用单边带
  `-2e-2 < model - ref <= reflected + 2e-2`（理论包络：偷走的能量不超过反射瓣）。
- **GPU 对拍**：`physical_gpu_scattering_media_match_cpu_two_flux_media`（L30 前名 `…_single_scatter_collapse`），2/3 层 × 静态/绑定
  共 6 次 dispatch，`max_rel = 5.995e-4`（阈值 3e-3），散射使 CPU 响应位移 1.71e-3 ~ 1.08e-2。
- **CPU pin**：`medium_collapse` 在 `scattering == 0` 时与 `prism_math::ops::exp` 逐 bit 相同；
  用 `f32::exp` 会差 1 ULP（这是该 pin 抓住的第一个真实 bug）。
- 测试计数：material `--lib` **1135/0**（+6）、shading `layered` **68/0**（+3）、authoring
  `--lib --tests` **276/0**；`prism_render_app` 的 GPU 用例 **1/0**，既有 `layered` 26 例回归 **26/0**。

##### 17.7.64.6 仍未完成

1. 角分布不守恒：散射能量全部并回直穿瓣，反射/透射的方向分布不变。
2. 多次散射主导情形高估（见 17.7.64.2 的 2.5 倍实测），未做多瓣展开或实时随机游走通道。
3. 彩色 `sigma_s` 折叠为通道均值，非灰介质是近似。
4. 绝对介质栈 IR（`pkg/prism_render_material/src/medium_stack.rs` 的 `MediumLayer`）没有 `g` 字段，
   各向异性只在 `MediumScattering::new` 拒绝，桥接层错误目前不可达（作为契约保留点）。
5. 无 `LayerParameter` 覆盖、编辑器无散射行，状态绑定也无法驱动散射。
6. 折射阴影、内部多次反射与 GI/透明队列的边界语义仍未做（属 §17.8.3 的独立能力档）。

#### 17.7.65 L25（二）：编辑器材质三视图（2026-12-31）

##### 17.7.65.1 视图与动作

`pkg/prism_editor_app/src/desktop_ui/material_panel.rs` 新增
`MaterialPanelView { Layers（默认）, Graph, Medium }`，附 `ALL`/`label()`/`action_key()`，键为
`material:view:layers` / `material:view:graph` / `material:view:medium`（`VIEW_BUTTON_WIDTH = 104.0`）。

三个切换按钮追加在**既有工具栏行**上（激活项显示 `[layers]`），因此工具栏以下每一行的历史坐标
不变——层行、成本行、状态行的点击测试不需要改。视图是纯呈现状态：`Action::View(_)` 只写字段，
不进 undo 历史、不改 revision/`dirty`、不动 `status`。

##### 17.7.65.2 内容

- 状态行前缀改为 `view: <label> | status: <status>`。
- **Graph** 视图：`graph: program hash={:016x} root={} nodes={}`、`graph: terminals=… interfaces=…
  media=… layers=… layer-nodes=…`、`graph: decision=… blocked=… layered response=composed|absent
  strategy=…`、`graph: bound response=… bound coverage=…`，再接与作者体相同的 5 条
  `layered cost …`；拿不到被准入程序时显示 `graph: unavailable (<reason>)`（例如
  `no admitted optical program for this profile`）。
- **Medium** 视图：外部介质（已声明值，或 `undeclared (implicit vacuum; bridge uses ior=…)`）、
  每层 `medium layer {i} {id}: ior=… absorption=[…] thickness=…`，以及绝对介质栈摘要
  `medium stack: name=… layers=… interfaces=… thickness=… scattering=none|present`；桥接失败显示
  `medium: unavailable (<LayerStackMediumError>)`，即桥接自己的拒绝原因，绝不修补数字。
- **Layers** 视图逐字节保持原样。

##### 17.7.65.3 布局约束与测试

摘要视图以“替换整段作者体”实现，行数少，因此落进与层行相同的 900 px 裁剪区，不会把按钮挤出可视区
（历史上成本行/状态行曾因挤压让 `coat:up` 不可点击）。视图按钮与 `material:undo` 同行。

新增 8 项测试：`starts_in_the_layers_view`、`view_switch_is_presentation_only`（revision/dirty/
`layer_stack` 调试串/status 全部相等，返回 Layers 后文本逐字节一致，`undo` 报 nothing to undo）、
`graph_view_summarizes_the_admitted_program`（计数/hash/root 与真实 `program.nodes()` 对齐）、
`medium_view_reports_the_bridged_stack`（`layers=1 interfaces=1 thickness=0.2500 scattering=none`）、
`medium_view_reports_a_rejected_bridge`、`unknown_view_target_still_fails`、
`view_buttons_are_reachable_at_900px`（三个命中框宽高 > 0 且与 `material:undo` 同行，再真实点击切换）、
`every_view_binds_only_rendered_keys`（绑定 ⊆ 渲染键）。

计数：`prism_editor_app --lib` **136/0**（基线 128 + 8）。

##### 17.7.65.4 仍未完成

1. ~~三视图都是只读摘要：没有图编辑、没有介质栈编辑（介质仍只能在 XML/代码里改）。~~
   已部分由 L26 关闭：介质视图可步进散射/吸收/厚度，图视图可选择与重排层；
   仍不能插入/删除层，见 `§17.7.67.5`。
2. Graph 视图只有计数与 hash，没有逐层/逐界面的连接关系图（没有拓扑边清单与层的出入射配对）。
3. 成本/预算仍是文本行，没有可视化，也没有“超预算行高亮”以外的交互。

#### 17.7.66 L26（一）：材质程序编译调度器（2026-12-31）

`§17.8.6` 的 GPU 材质编译调度此前只有设计文字：谁先编译、重复请求怎么合并、缓存多大、
可见性优先级如何生效，都没有一处可以在 CPU 上被钉住的语义。本轮把**调度决策**从设备与生成器里
拆出来，落成 `pkg/prism_render_material/src/schedule.rs`（922 行）——它不碰 GPU、不改生成器，
只回答“这一帧应该编译哪些变体、哪些被合并、哪些被推迟、哪些被丢弃”。

##### 17.7.66.1 变体键与特征集

变体身份是 `ArchetypeKey { topology_hash, features, abi_version, compiler_version }`，
`same_variant` 逐字段相等才复用。特征集 `MaterialFeatureSet(u32)` 用位集描述能力开关
（`FILM`/`SPECTRAL`/`SCATTERING`/…/`COVERAGE` 等），并提供 `contains`/`intersects`/`union`/
`from_bits`（未知位返回 `None`，避免把未来位静默当成当前能力）。把 `abi_version` 与
`compiler_version` 放进键里，意味着生成器输出格式一变、缓存自然整体失效，不依赖调用方记得清缓存。

##### 17.7.66.2 准入、派发与缓存

`CompileScheduler` 的三段语义：

1. **请求**（`request`/`request_batch`）：命中缓存直接 `Cached`；与在队列或 in-flight 中同键的请求
   合并成 `Coalesced`（`source_bytes` 取两者较大值，避免同键不同尺寸的抖动）；否则入队并分配单调
   递增 `sequence`。队列满时若新请求更紧急则驱逐最弱队列项（`rank` 最大、`sequence` 最大），
   否则新请求本身被拒，两条路径都计入 `dropped` 并出现在下一次 `tick` 的 `SchedulePlan.dropped` 里。
2. **派发**（`tick(frame)`）：按 `RequestPriority`（`Visible` < `Prefetch` < `Idle`，声明序即派发序）
   再按 `sequence` 出队，受 `max_per_frame`（默认 4）与 `max_in_flight`（默认 2）双重约束；
   被 in-flight 上限挡住的项计入 `deferred`，被每帧上限挡住的**不算** stall，只是留到下一帧。
   `Visible` 的 `deadline_frame` 是当前帧，`Prefetch` 是 `frame + 8`，让下游能区分“已经迟了”和“还早”。
3. **完成**（`complete`）：把键放进 LRU 缓存（容量默认 512，`0` 表示禁用缓存），淘汰只计 `evicted`、
   不混进 `dropped`；重复完成或未知键报 `DuplicateCompletion`/`UnknownRequest` 且不改变状态。

`request_batch` 先按 `(priority, key, source_bytes)` 全序规范化再入队，因此**同一集合任意输入顺序
得到同一 plan**（结果仍按输入序回填），这是“帧内多处申请编译”能确定性复现的前提；单条 `request`
则保持到达顺序的 FIFO，因为帧内调用点本身有先后语义。

##### 17.7.66.3 统计与不变量

`SchedulerStats` 是 12 个累计计数器，测试脚本化 40 步断言九个累计量逐步非降，并钉住三条不变量
（请求 = 合并 + 新建 + 丢弃、在飞 = 已完成 + 仍在飞、缓存 = 命中 + 未命中 − 淘汰）。
两个固定种子各跑 1000 步随机操作，断言 `pending ≤ 6`、`in_flight ≤ 2`、`cached ≤ 4`、
plan 无重复键且 `complete` 不 panic；这就是“调度器不会因为错误调用序列失控”的证据。

##### 17.7.66.4 边界

1. 只是决策层：不调用设备、不生成 WGSL、也没有常驻调度线程，接入 `execution`/`render_state`
   的消费方仍需另做（这也是 `§17.8.6` 只算“半边”的原因）。
2. `deadline_frame` 只是建议值，没有违约计数器与超时降级策略。
3. 变体键不含纹理/采样器绑定集合，MaterialX 纹理差异仍由调用方并入 `topology_hash`。

#### 17.7.67 L26（二）：图/介质视图可编辑与散射持久化（2026-12-31）

L25 的三视图是只读摘要，且当时留下一个真实缺口：`MediumScattering` 进了 IR 与生成器，
却没进文档序列化。因为 `apply_layer_stack_edit` 每次都要走 `LayerStack::from_document` →
改 → `apply_to_document`，任何“只加编辑变体、不加序列化”的写法都是空操作——散射会在往返中
被静默丢掉，发布产物也就丢掉了它。本轮按此把两件事一起做。

##### 17.7.67.1 散射进入文档

层元素新增**可选** input `medium_scattering`（`float`，只写 `sigma_s`，各向同性 `g ≡ 0` 仍不暴露）：

- 只在层确实散射时写出；`sigma_s == 0` 在模型里归一到 `None`，因此**从不写出 `0`**；
- 没有该 input 的旧文档读回 `None`，**逐字节与逐位 hash 都不变**（无散射 pin
  `15020391633356239842`/`9603015295641688387`/`12329716152669460912` 不受影响）；
- 非法值语义：非数字 → `InvalidXml`；负值/非 float 类型 → `MalformedDocument`；`"0"` → `None`。

##### 17.7.67.2 介质视图步进

选中层后三个步进（全部走 `LayerStackWorkbench` 编辑流，因此 revision +1、dirty、验证 stale、可 undo）：

| 动作键 | 语义 | 夹紧 |
| --- | --- | --- |
| `material:view:medium:scattering:up|down` | `sigma_s` ±0.05，归零写回 `None` | `[0, 4]` |
| `material:view:medium:absorption-up|down` | 三通道同步 ±0.05（一次编辑只 +1 revision，保持色相） | 逐通道 `[0, 64]` |
| `material:view:medium:thickness-up|down` | 厚度 ±0.05 | `[0, 100]` |

散射归零后 `program hash` 与从未设置散射时逐位相同——这是“关掉散射”不是“加一个 0 值介质量”的证据。

##### 17.7.67.3 图视图选择与重排

`material:view:graph:select:{id}` 选中层，`material:view:graph:up|down` 复用 `move_layer` 重排。
越界不改文档，原因写进 status 行；重排后 `LayerIdentity` 跟随层（L22），因此状态绑定与新顺序下的
`sample_and_apply` 仍驱动原来那一层（测试断言驱动的是 coat 而不是 base）。

##### 17.7.67.4 测试与验证

面板 10 项（散射步进 + revision/dirty/stale/undo、散射夹紧与 hash 回退、吸收三通道与夹紧、
厚度夹紧、无选择报错、图选择与重排保持 identity、越界不改文档、重排后绑定仍指向原层、
编辑与 undo 后视图不变、900 px 逐按钮真实点击）、authoring 4 项（散射 XML 往返、`sigma_s=0`
删除 input 且 hash 逐位相同、非法值语义、workbench 编辑 bump revision 且 undo 回 hash）。

计数：`prism_editor_app --lib` **146/0**（基线 136 + 10）、
`prism_render_material_authoring --lib --tests` **280/0**（19 个目标，基线 276 + 4）、
`prism_render_material --lib` **1151/0**（基线 1135 + 16 个调度器测试）。

##### 17.7.67.5 仍未完成

1. 严格旧 reader 会拒收带 `medium_scattering` 的文档（当前唯一读者是本 crate，故未加版本协商）。
2. 散射 > 0 会改变 program hash，下游若有散射栈的 hash pin 需更新；面板只暴露各向同性 `g = 0`。
3. 图视图仍不能插入/删除层，只能选择与重排；六个步进按钮在窄于 900 px 时可能换行，未测。

#### 17.7.68 L27：分层接口的绒面（cloth sheen）瓣（2026-12-31）

L27 把引擎已有的布料绒面（Charlie sheen）函数搬进分层传输：一个接口除了镜面 GGX（可带法线方差、
各向异性、glint、薄膜）之外，还能再叠加一条**纤维回射瓣**。绒面与镜面是同一接口上的两个瓣，不是新增
一层，因此层栈拓扑、能量记账与介质记录都不变。

##### 17.7.68.1 IR：`InterfaceSheen` 与单点准入

| 项 | 位置 | 语义 |
| --- | --- | --- |
| `InterfaceSheen { roughness, weight }` | `pkg/prism_render_material/src/optical.rs:654` | 绒面瓣的两个自由度：Charlie 粗糙度与强度 |
| `InterfaceSheen::new` | `:675` | 非有限 → `NonFinite`；`roughness ∉ (0, 1]`、`weight ∉ [0, 1]` → `OutOfRange` |
| `IDENTITY` / `is_identity` | `:690` | `weight == 0` 即恒等，不写 hash、不发 WGSL |
| `OpticalProgram::interface_sheen` | `:1098` / `:1350` | 查询某接口的绒面；无则 `None` |
| `OpticalGraphBuilder::layered_sheen_interface` | `:1763` | 8 参一次性组合：`eta_a, eta_b, roughness, normal_variance, anisotropy, film, glint, sheen` |
| `push_interface` 写入 | `:1868` | **只在非恒等时** `interface_sheen.insert(id, sheen)`，故 `None` 与 `Some(IDENTITY)` 都保持旧 hash |

hash 只对非恒等绒面追加一个标记段，所以“没提过绒面”和“显式写了 `weight = 0`”逐位同 hash。既有
`layered_rough_interface` 保持 7 参（内部传 `None`），`prism_render_app` 的既有测试因此零改动。

##### 17.7.68.2 CPU 路径：`interface_sheen_beam`

`pkg/prism_render_shading/src/layered.rs` 的 `Op::Layer` 多了一个 `sheen: Option<InterfaceSheen>` 字段，
`prepare` 与 `evaluate_values` 都把它带上；新函数 `interface_sheen_beam(normal, view, light, sheen) -> f32`
（约 `:2589`）复用引擎自己的 Charlie 实现（`gi::env_brdf::sheen_clearcoat::{charlie_ndf,
charlie_visibility}`），而不是在材质侧另写一份微表面：

```
visibility = charlie_visibility(n·v, n·l, roughness)
half       = normalize(v + l)
ndf        = charlie_ndf(n·h, roughness)
fibre      = weight * (1 - n·h)^5 * ndf * visibility * cos_l
```

- `n·v ≤ 0`、`n·l ≤ 0`、`weight ≤ 0` 或任何非有限中间量都返回 0，故瓣永远不会把能量推成负值或 NaN。
- 加法位置在既有 GGX 镜面块**之后**，且不依赖 GGX 是否启用（`roughness == 0` 的平滑接口也能有绒面），
  也不依赖 glint / 各向异性 / 薄膜分支的选择：它们是同一接口的并行瓣。
- 由于 `weight == 0` 时 `sheen()` 返回 `None`，绒面关闭的栈在 CPU 侧同样逐位走旧路径。

`gi/env_brdf/sheen_clearcoat.rs` 的实测能量界（供断言选取）：`E_raw(µ, r) = ∫ D·V·cos_l dω` 在
`µ ≥ 0.05, r ∈ [0.05, 1]` 最大 **0.835**，0/30/60/85° 入射全部 ≤ 0.75；只有 `µ < 0.01 且 r < 0.1` 的
掠射极窄角落会到 **1.083**（Charlie Λ 在掠射低估，属引擎既有行为，`sheen_directional_albedo` 用 clamp
收口）。分层侧因此按 `weight ≤ 1` 加该项，不额外缩放。

##### 17.7.68.3 实时生成与 WGSL

`pkg/prism_render_app/src/shaders/native_layered_primitives.wgsl` 新增四个纯函数：
`prism_layer_sheen_ndf`、`prism_layer_sheen_lambda_helper`、`prism_layer_sheen_lambda`、
`prism_layer_sheen_lobe`（Charlie NDF + Charlie Smith + Schlick 边缘项）。生成器
`directional_codegen/transport.rs` 只在接口带绒面时，为每个接口、每一侧（view / light）追加一个
`let layer_fibre{id} = prism_layer_sheen_lobe(...)` 并把它加到镜面响应上（`… + layer_fibre`），镜面项
本身不删除；绒面-free 的接口不写任何相关文本。

体积与开销：绒面不进入 NDF/Smith 的共享积分，也不改变分支权重（它不改变光线怎么走），只加一条寄存器
与一次函数调用；40 组组合（2/3 层 × roughness × weight × 静态/绑定）全部 `< 64 KiB` 且大括号配平。

##### 17.7.68.4 作者侧与编辑器

`LayerParameter` 由 14 增至 **16**（前文 §17.7.15/§17.7.52 的 8/10/12 计数是各自切片的快照），新增
`SheenWeight`（`float`/`Unitless`/`NonColor`，`0.0..=1.0`）与 `SheenRoughness`（`MIN_POSITIVE..=1.0`），
两者都是**静态**（`dynamic: false`、`affects_permutation: true`、`STATIC_INVALIDATION`）：

| 层 | 契约 |
| --- | --- |
| `LayerSpec` | `sheen_weight`（默认 0.0）、`sheen_roughness`（默认 0.5），`sheen() -> Option<InterfaceSheen>`（weight 0 → `None`） |
| MaterialX 扩展 | 每个 `<prism_layer>` **总是**写 `sheen_weight` / `sheen_roughness` 两个 `typed_input`；读时 `take_optional`，缺省即恒等，故旧文档解析为零绒面且逐字节重写不变 |
| `lower()` | 统一走 `layered_sheen_interface(...)`，绒面恒等时内部传 `None` |
| 状态绑定 | 两参数属静态标量，因此可被 `StateBinding` 驱动（`tests/state_binding.rs` 的静态集合已含两者） |
| 编辑器 | 参数行由 `LayerParameter::ALL` 自动渲染，短名 `sheen_w` / `sheen_r`，动作键 `material:layer:{id}:param:sheen_weight\|sheen_roughness` |

##### 17.7.68.5 证据

| 维度 | 数字 |
| --- | --- |
| `prism_render_material --lib` | **1155 passed / 0 failed**（基线 1151 + 4 个绒面生成器测试） |
| `prism_render_shading --lib layered` | **73 passed / 0 failed**（基线 68 + 5） |
| `prism_render_material_authoring --lib --tests` | **282 passed / 0 failed**（19 个目标，基线 280 + 2） |
| `prism_editor_app --lib` | **146 passed / 0 failed**（参数行自动渲染，只加两个匹配臂） |
| 绒面-free 字节/hash | 2/3/4 层 identity 与“从未提及绒面”的参考 hash、静态体、绑定体全部逐位相同；文本里不出现 `layer_fibre` / `prism_layer_sheen` |
| naga 30 校验 | 40 组（2/3 层 × roughness `{0.1,0.35,0.6,0.9}` × weight `{0.25,0.5,1}` × 静态/绑定）全部 parse + validate |
| WGSL 漂移 | 4 个新 helper 与出厂 `native_layered_primitives.wgsl` 逐函数归一化后完全一致 |
| 互易/归零 | `interface_sheen_beam` 在 `(75°,40°)/(35°,60°)/(50°,50°)` 三组几何上互易（容差 `1e-5`），`weight == 0` 时逐位为 0 |

##### 17.7.68.6 仍未完成

1. 绒面是**接口**属性，没有布料特有的经/纬向拉伸、纤维方向或多次散射近似；需要真实布料时仍要一层
   表面级 `sheen`（`reference_pt_adapter` 的 OpenPBR 路径）。
2. 两个参数是静态的：运行时改绒面要重建程序（与 glint 同一档）；引擎既有的
   `sheen_directional_albedo`/`bake_sheen_lut` 还没有接进分层路径的能量补偿。
3. 没有针对绒面的 CPU↔WGSL 数值对拍（现有证据是“WGSL 文本逐函数一致 + 生成体 naga 通过 + CPU 侧
   互易/归零/能量界”），也没有 GPU 侧的绒面对拍用例。
4. 预设库（L23）尚未使用绒面；`graph` 视图不显示绒面的存在与条数。

#### 17.7.69 L27（二）：邻层插入与资产提交报告（2026-12-31）

L27 的编辑器部分补两个作者动作，都只走既有 workbench 编辑流，没有新增文档字段：

| 动作键 | 行为 |
| --- | --- |
| `material:layer:{id}:insert-above` | 在 `id` 之上插入同参数层：复制邻居的 `surface`、`interface`（`eta_a`/`eta_b`）、`medium`（吸收/厚度）与 `interface_roughness`，名字由 `unique_layer_id(stack, "layer")` 生成（`layer`、`layer-2`…） |
| `material:layer:{id}:insert-below` | 同上，插在 `id` 之下（`index + 1`） |
| `material:report` | 把当前修订压成**一行**报告写进面板状态，不编辑文档 |

- 插入走 `LayerStack::insert_layer` → `LayerStackWorkbench::insert_layer` 同一条路径，因此 revision+1、
  dirty 置位、进入 undo 历史、失败时文档不变；插入后自动选中新层，状态为
  `inserted layer {new} {above|below} {id} (revision {n})`。
- 资产报告是**只读**投影：`report: {name} rev={n} layers={n} film={mode} validation={status}{stale}
  decision={Decision} admitted={bool} hash={016x} xml={bytes}B`。它重新求一次 preview、读已记录的验证摘要
  与 XML 导出大小，不改 revision、不清 dirty、不写验证报告，也不产生 undo 条目；没有可用 program 时
  `hash=0000000000000000`。
- 两个动作都在 Layers 视图的层行按钮组里（`Add ^` / `Add v`，各 60 px，置于 `Rough -` 之前），
  `Report` 按钮置于工具栏 `Publish` 之后；1400×900 下所有命中框仍可点击，工具栏行位置不变。

仍未完成：图/介质视图里还不能插入或删除层（只有 Layers 视图有入口）；没有“复制层”（需要给
`LayerSpec` 增加重命名入口或 `LayerStack::duplicate_layer`）；报告只有一行摘要，没有逐资源明细与
资产提交单导出。

#### 17.7.70 L28：预设外部清单、复制层与目录列表动作（2026-12-31）

L28 收的是“作者与流水线的接口”，不是新的渲染能力：预设库此前只有 Rust 侧目录
（`MaterialPreset::ALL`），外部资产流水线无法枚举、也无法判断自己引用的 tag 是否还有效；编辑器能插入
邻居层，却不能“复制这一层”；面板也没有任何地方能打印随包发布的预设清单。

##### 17.7.70.1 版本化文本清单

| 项 | 位置 | 语义 |
| --- | --- | --- |
| `PRESET_MANIFEST_VERSION = 1` | `layer_stack_authoring/src/presets.rs` | 行文法/表头键/`layers` 含义任一变化都必须升版本 |
| `PRESET_MANIFEST_MAGIC = "prism_presets"` | 同上 | 表头首 token |
| `preset_manifest() -> Result<String, PresetError>` | 同上 | 逐行 `preset <tag> layers=<n>`，表头 `prism_presets version=1 count=6`；顺序即目录顺序，输出确定 |
| `PresetManifestEntry { tag, layers }` | 同上 | 与 `MaterialPreset::name()` 可直接比较 |
| `parse_preset_manifest(&str)` | 同上 | **纯语法**：版本、`count`、重复 tag、非法行；不看目录 |
| `check_preset_manifest(&str)` | 同上 | 与实时目录对账：顺序、tag 存在性、层数、条目总数 |
| `preset_from_tag(&str) -> Option<MaterialPreset>` | 同上 | 精确反解，未知 tag 为 `None`（不做最近匹配） |
| `PresetManifestError` | 同上 | `MalformedHeader`/`UnsupportedVersion{found,supported}`/`CountMismatch`/`MalformedLine{line}`/`DuplicatePreset`/`UnknownPreset`/`LayerCountMismatch`/`OrderMismatch`/`Preset` |

设计要点是**两段式**：`parse` 只判语法，`check` 才建栈比对。这样外部工具可以在没有引擎构建能力的环境里
先做语法校验，而引擎侧用 `check` 拒绝“清单与目录不一致”的发布；版本不匹配直接拒绝（`UnsupportedVersion`）
而不是猜测迁移，因为迁移语义只能由升版本的人定义。

实测：`preset_manifest()` 的表头为 `prism_presets version=1 count=6`，六行分别为
`automotive_paint/brushed_metal/frosted_glass/car_paint_flakes/skin_like/snow`；用编辑过的文本（换 tag、
改层数、改版本、删条目、交换顺序、重复行、非法数字、多余字段）逐条验证了上述八类错误。

##### 17.7.70.2 面板：复制层与目录列表

| 动作键 | 行为 |
| --- | --- |
| `material:layer:{id}:copy` | 在该层**上方**复制一个新层，全参数一致（表面身份除外），新层拿到新身份 |
| `material:presets` | 打印清单：`presets: automotive_paint layers=4, …, snow layers=3 (manifest version 1)`，只读 |

`copy_layer` 的实现刻意与“插入邻居层”不同：它先把源层的**每一个** `LayerParameter`（除 `SurfaceSchema`/
`SurfaceContentHash`，这两个由 `LayerSpec::new` 携带）读进 `source_values`，再改草稿。顺序很关键——
先读后改，复制值就不会被插入动作本身污染；同时因为 `LayerIdentity` 由栈分配器给出，复制层与源层身份不同，
状态绑定与介质桥接仍指回源层，而不是意外指到副本上。

`material:presets` 也刻意不自己遍历 `MaterialPreset::ALL`：它调 `preset_manifest()` 再 `check_preset_manifest()`，
所以面板、外部流水线、测试读的是同一份文本，清单漂移会在面板里变成一条错误状态，而不是静默不一致。

##### 17.7.70.3 证据

| 维度 | 数字 |
| --- | --- |
| `prism_render_material_authoring --lib --tests` | **284 passed / 0 failed**（19 个目标，基线 282 + 2 个清单测试） |
| `prism_editor_app --lib` | **150 passed / 0 failed**（基线 148 + 2） |
| 清单往返 | `preset_manifest` → `parse` → `check` 全等；逐行重建与原文逐字节相同 |
| 清单拒绝 | 版本 +1、`count=99`、未知 tag、层数 4→3、重复行、`layers=-1`、空文本、表头多字段、少一条目、交换两条目，共 10 类全部报出对应错误 |
| 复制层 | 十个高级参数（粗糙度/法向方差/各向异性/旋转/膜 IOR/膜厚/glint 密度/glint 尺度/绒面权重/绒面粗糙度）逐项与源层相等；身份不同；一次 undo 整体撤销 |
| 目录列表 | 状态以 `presets: ` 开头，含六个 tag 与 `manifest version 1`；不改进 revision、不置 dirty |

##### 17.7.70.4 仍未完成

1. 清单是**内置目录的快照**，没有“从磁盘加载外部清单并覆盖目录”的入口，也没有版本迁移链（只有拒绝）。
2. `copy` 只复制参数，不复制层上的状态绑定或验证结论；复制后仍要重新验证才能发布。
3. 发布产物仍是两个平级文件而不是一个目录，`publish` 的“目录级原子”缺口未关闭。

#### 17.7.71 L29：介质多次散射的模型选型实测（2026-12-31）

L25 已交付单次散射塌缩（`medium_collapse`）：散射能量按 `albedo * (1 - exp(-tau))` 全部并入前向束。它的失效区间是已知的——高反照率厚介质把大部分本该返回的多次散射光记成透射。本轮先量化，再决定是否换模型。

##### 17.7.71.1 三种口径

- **参考**：`reference_pt::medium_stack` 的有界随机游走（`reference_transmitted`），20 000 walks、法向入射、`sigma_t` 固定、厚度 1、无界面耦合，分别给出透射与反射通量。
- **在役模型**：`medium_collapse(absorption, scattering, thickness, cosine, twice)`，即 L25 交付的塌缩。
- **候选模型**：Kubelka–Munk 双通量（two-flux）闭式解，`a_km = 1/albedo`、`b = sqrt(a_km^2 - 1)`、`sd = sigma_s * d`，
  `R = sinh(b sd) / (a_km sinh(b sd) + b cosh(b sd))`、`T = b / (a_km sinh(b sd) + b cosh(b sd))`，`albedo >= 1` 时取 `(sd/(1+sd), 1/(1+sd))`。

##### 17.7.71.2 实测（透射 / 反射）

| 反照率 | 光学厚度 | 参考透射 | 参考反射 | 在役模型透射 | KM 透射 | KM 反射 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 1 | 0.44329 | 0.09907 | 0.68394 | 0.39544 | 0.22338 |
| 0.50 | 5 | 0.01338 | 0.11503 | 0.50337 | 0.01222 | 0.26791 |
| 0.80 | 1 | 0.54385 | 0.21072 | 0.87358 | 0.44513 | 0.37785 |
| 0.80 | 3 | 0.14514 | 0.28433 | 0.80996 | 0.12483 | 0.48968 |
| 0.80 | 5 | 0.03650 | 0.28424 | 0.80135 | 0.03736 | 0.49907 |
| 0.95 | 1 | 0.62383 | 0.30121 | 0.96839 | 0.48415 | 0.46745 |
| 0.95 | 3 | 0.27601 | 0.48514 | 0.95249 | 0.20283 | 0.66640 |

（`albedo=0.5, tau=3` 与 `albedo=0.95, tau=5` 因参考游走在掠射采样上退化被跳过。）

##### 17.7.71.3 裁决：本轮不切换，先补“介质反射出口”

- **透射**上 KM 压倒性更好：厚介质 `albedo=0.8, tau=5` 参考 0.03650，KM 0.03736（误差 2.4%），在役模型 0.80135（误差 21 倍）。
- 但 KM 把大量能量记进**反射**（同点 0.49907 对参考 0.28424，`R + T = 0.536` 而参考 0.321），而在役模型把非束能量全部记进**前向**。
- 分层传输只消费**透射束**：介质反射没有出口（`Op::Layer` 只把束传给下一层，接口反射由 Fresnel 负责）。直接换成 KM，等于把本该返回观察者的能量静默丢弃，透射材质会变暗，而这不是物理变暗、只是记账变暗。
- 因此在役模型保留，本轮只把测量固化成仪器与本节记录。**解锁条件**：分层传输新增一个“介质散射反射瓣”（与 L27 的绒面瓣、L20 的 glint 瓣同一挂载点，从 `Op::Layer` 向观察者方向吐出一份漫反射），届时 `T` 取 KM、`R` 取 KM 的反射项，能量才能在两个出口之间守恒。
- **状态（2026-12-31，L30）**：解锁条件已满足并在 §17.7.74 落地——反射出口 `interface_medium_reflection_beam` 与双通量 `medium_two_flux` 同时接入，`§17.7.74.4` 给出 GPU 对拍与参考游走的证据；本节表格保留为选型时的原始测量。

##### 17.7.71.4 仍未完成

- 介质散射反射瓣未实现，因此 KM 未接入；`twice` 路径若接入需要按双倍路径长度重算 `sd`，会在同一处一次性改 CPU 与 WGSL 孪生。
- 参考游走在低反照率掠射角采样退化，`intersections` 预算内拿不到样本的格点直接跳过，故上表缺两行。

#### 17.7.72 L29（二）：发布的崩溃安全两阶段提交（2026-12-31）

L16 的发布动作只做了“每个文件各自 `tmp` + `rename`”，于是两个文件之间仍有窗口：`xml` 换新、`manifest` 失败时，目录里会留下**新 xml 配旧 manifest**（或反过来），读起来像一次成功发布。

##### 17.7.72.1 协议

1. **先全部落盘**：两个载荷各自写入 `.<name>.tmp`，并 `File::sync_all()` 刷到设备；任一步失败即清理临时文件返回错误，此时目录**一个字节都没变**。
2. **再按对换名**：`rename(xml.tmp, xml)` 之后 `rename(manifest.tmp, manifest)`。
3. **回滚**：第二次 `rename` 失败时把第一次换掉的 `xml` 恢复成上一版（先前不存在则删除），保证目录回到发布前的状态。
4. **目录同步**：成功后对目录句柄做一次 best-effort `fsync`，失败不影响发布结论。

##### 17.7.72.2 边界与证据

- `rename` 是这里唯一的原子原语且只覆盖单文件，因此“两个文件同时出现”在 POSIX 目录里做不到；本协议的目标不是让读者**永远**看到成对文件，而是让**失败的发布不留下半对**。
- 新增测试 `material_panel_publish_keeps_the_previous_pair_when_a_write_fails`：先成功发布一版，再用一个同名目录占住 manifest 路径，改参数并重新验证后发布；断言结果 `Failed`、`smooth.xml` 恢复为上一版、目录里不残留临时文件。
- 既有 `material_panel_publish_reports_io_errors_without_partial_files`、`..._overwrite_is_idempotent` 继续通过，说明成功路径的字节与目录内容未变。

##### 17.7.72.3 仍未完成

- 真正的目录级原子需要“每次发布一个版本目录 + 顶层指针”，会改变对外布局与清单字段，未在本轮做。
- 回滚本身也是多次文件操作，进程在回滚途中被杀仍可能留下半对；需要请求侧校验（清单里的 `xml_bytes` 与文件长度、`program_hash`）才能闭合，本轮未加。

#### 17.7.73 L30（一）：发布清单携带能力档（2026-12-31）

发布清单此前只记录 `decision`、`program_hash`、五项分层成本与文件名，**没有记录程序是用哪种能力档编译的**：同一个 `program_hash` 链路里，薄膜走三通道还是光谱采样、介质是纯吸收还是单次散射，属于编译期模式而不是几何，拿不到这些字段的资产管线只能回读 XML 或重新编译才能发现漂移。

##### 17.7.73.1 新增字段

| 字段 | 取值 | 来源 |
| --- | --- | --- |
| `film_spectrum` | `three_channel` / `spectral` | `LayerStackPreview::film_spectrum`（`FilmSpectrum::as_str`） |
| `medium_model` | `absorption_only` / `single_scatter` | `LayerStackPreview::medium_model`，经面板侧 `medium_model_name` 映射 |

- 两个字段紧随 `publish_verdict`，取值用编译期的稳定 tag 而不是 `Debug` 名，避免内部枚举改名污染资产格式。
- `medium_model_name` 刻意留在编辑器侧：清单字符串是清单的契约，改它不该牵动材质 crate 的 API。
- 顺带删掉 `write_publish_files` 上方一段被 L29 两阶段提交取代的旧文档注释（同一函数出现了两段矛盾的说明）。

##### 17.7.73.2 证据

- `material_panel_publish_writes_xml_and_manifest_from_the_gate` 增加两条断言：`film_spectrum == "three_channel"`、`medium_model == "absorption_only"`。
- 新增 `material_panel_publish_manifest_records_the_spectral_mode`：切到 `material:spectral:spectral` 后验证并发布，清单里 `film_spectrum == "spectral"`。
- `-p prism_editor_app --lib` 152 passed / 0 failed（基线 151 + 1）。

##### 17.7.73.3 仍未完成

- `medium_model` 目前只可能在面板里取到 `absorption_only`（面板尚未提供散射输入，散射经 XML 或会话编辑进入），因此该字段的 `single_scatter` 取值还没有面板级用例。
- 清单版本号仍是 1：新增字段是向后兼容的**读取侧**扩展，但严格读者若做字段白名单需要同步；版本升级留到下一次破坏性变更一起做。

#### 17.7.74 L30（二）：介质散射的反射出口与双通量透射（2026-12-31）

§17.7.71 的裁决把“介质反射出口”列为切换双通量（Kubelka-Munk）的前置条件：当时的在役模型把每一个非弹性光子都折进前向束，厚介质透射因此高估到 21.9 倍（`albedo=0.8, tau=5`：模型 0.80135，参考 0.03650），而光学上本该返回观察者的那部分能量在分层传输里**没有出口**。本轮把这个出口补上，并同时把透射切到双通量——两个出口必须一起改，否则只是把能量从一处搬到另一处。

##### 17.7.74.1 双通量库

`medium_two_flux(absorption, scattering, thickness, cosine, twice) -> ([f32; 3], [f32; 3])`（`pkg/prism_render_shading/src/layered.rs:1964`）返回 `(T, R)` 两束，逐通道：

- `sigma_t = sigma_a + sigma_s`、`a_0 = sigma_s / sigma_t`、板内光学距离 `sd = sigma_s * thickness * (twice ? 2 : 1) / cos`；
- `a_0 >= 1`（无吸收）：`T = sd / (1 + sd)`、`R = 1 / (1 + sd)`；
- 否则 `a = 1 / a_0`、`b = sqrt(a² - 1)`、`den = a·sinh(b·sd) + b·cosh(b·sd)`、`T = b / den`、`R = sinh(b·sd) / den`；
- `sigma_s <= 0` 走历史 Beer 项，**逐位**等于旧的 `medium_collapse`（`cosine <= 0` 的早退只留在散射分支，因为塌缩的退化角在该分支不可达）。

`T + R <= 1` 由构造保证（`a_0 == 1` 时恰好等于 1），把散射份额拆成两束不可能造能量。`sinh`/`cosh` 在两侧都用 `0.5 * (e^x ∓ e^-x)` 手写展开而不是调库函数：CPU 与 WGSL 必须是同一棵表达式树，否则两边各差几 ULP，反射瓣这种“小量叠加”会把误差放大。`b·sd` 超过 80 时 f32 指数溢出，两侧都饱和到 `80.0`；该处比值已收敛到半无限厚极限 `(0, a - b)`，饱和复现到 f32 噪声内。

##### 17.7.74.2 反射出口

`interface_medium_reflection_beam(normal, view, light, eta, absorption, scattering, thickness) -> f32`（`layered.rs:2811`，WGSL 孪生 `prism_layer_medium_reflection`）：

- `lobe = R_mean · (cos_l / π) · t_v · t_l`，与 `prism_layer_sheen_lobe` 同一 `BRDF · cos(light, n)` 约定，可以直接加进反射响应；
- `R_mean` 是三通道算术平均（瓣是标量，束是矢量：三束反射无法各自挂到同一个标量上，这是一个显式记账损失）；
- 板内余弦取 `sqrt(cos_v · cos_l)` 而不是 `cos_v`：除以约定里的 `cos_l` 后瓣必须对 `(view, light)` 对称，几何均值在法向入射与 `view == light` 时仍等于真实余弦，并且让互易性可测；
- 两次穿界面的 Fresnel 透射 `t_v · t_l` 折进来，配合 `R <= 1`、`cos_l / π <= 1/π`、`t_v · t_l <= 1` 把响应压在 `1/π` 以下；非正/非有限散射系数与 IOR、退化几何、任何非有限乘积一律返回 0。

生成器（`directional_codegen/transport.rs:1176`）在每个散射层发一次

```wgsl
let layer_mrefl7 = prism_layer_medium_reflection(layer_n0, layer_lsl0.direction, layer_lsl0_target_direction, layer_eta6, layer_abs7, layer_sct7, layer_thickness7);
```

并把它并入反射项列表。方向取**当前 scope** 而不是折射后的 child scope：child 是过界面之后的方向，属另一个量。无散射的栈不发这个寄存器，静态/绑定源码字节保持不变（pin 仍是 19799 / 26953 / 34022 B）。

##### 17.7.74.3 半球求积表必须同源

GPU 对拍首轮失败（`2l_mixed_boundfalse`：GPU 3.0112033 / CPU 3.0143452，差 3.14e-3，预算 3.0e-3）。逐一核对后确认余弦来源、薄膜、分支权重、`twice`、厚度五项两侧完全一致，差异来自 **CPU 半球求积表**：`transport.rs:218` 展开的 `layer_qat1`/`layer_qat2` 已经改用双通量，而 `layer_optics` 的 `attenuation` 闭包（`layered.rs:2155`）仍在用旧塌缩，于是 `return_factor` / `escape` / `diffuse_reflectance` 两侧不是同一个数，再经 `layer_ol_rf` → `layer_l_eff` → `layer_l_gain` 进入直射。

修复只有一处：`attenuation` 在 `scattering > 0` 时改走 `medium_two_flux(..).0`，`scattering == 0` 仍走旧塌缩。这也是本轮唯一的行为性改动——散射层的内部回返、逃逸与漫反射率现在按双通量透射积分，而不是按塌缩。

一个用于定位的现象值得记下来：把瓣在两侧都换成常数 1.0，相对差仍是 4.2e-3；两侧都关掉，仍剩 1.45e-3。这说明残差里没有瓣公式或瓣方向的份额，只能来自求积表。

##### 17.7.74.4 证据

| 项 | 结果 |
| --- | --- |
| GPU 对拍 `physical_gpu_scattering_media_match_cpu_two_flux_media` | **1 passed**，`max_rel = 4.795542e-4`、`max_abs = 8.97789e-3`（预算 `ROUGH_RESPONSE_TOLERANCE = 3.0e-3` 绝对） |
| 对拍自身诊断 `moved` | 2l_mixed 1.0140419e-2、2l_both 9.9954605e-3、3l_middle 1.3045222e-3 |
| `-p prism_render_shading --lib` 全量 | **3533 passed / 0 failed / 7 ignored** |
| `-p prism_render_shading --lib layered` | 76 passed / 0 failed / 1 ignored |
| `-p prism_render_material --lib` | **1157 passed / 0 failed** |
| `-p prism_render_material --lib directional_codegen` | 64 passed / 0 failed |
| CPU 能量界 | `medium_two_flux_keeps_energy_bounded_and_reduces_to_beer`：`sigma_s == 0` 与塌缩 `to_bits` 逐位相等；`a_0 == 1` 时 `T + R == 1`；4×4×2 网格全程 `T + R <= 1` |
| 对参考的真实性 | `medium_two_flux_tracks_the_reference_walk_better_than_the_collapse`：每点相对误差 ≤ 0.35，`albedo=0.8, tau=5` 绝对误差 ≤ 0.01，塌缩同点 > 0.5 |
| 反射瓣互易与能量界 | `medium_reflection_lobe_is_energy_bounded_and_reciprocal` |
| 生成器 | `scattering_media_emit_the_reflection_outlet_and_validate`：2/3 层 × `sigma_s ∈ {0.5, 2.5}` × 厚度 `{0.3, 2.0}` × static/bound，naga 30 全通过，每个散射层恰好一处 `prism_layer_medium_reflection(`，源码 < 64 KiB |
| 无散射字节 | `scattering_free_stacks_keep_their_transport_bytes`：19799 / 26953 / 34022 B 不变 |

##### 17.7.74.5 仍未完成

- 反射瓣把三通道反射折成标量：掠射或强吸收介质里 R、G、B 差得远时会丢色，要保色得让瓣变成 `vec3` 并贯穿到 direct 累加（会改动响应接口与一批调用点）。
- 求积表现在按双通量透射积分，但 `escape` 仍按“非弹性即前向”的老假设分配回返比例；高反照率厚介质里这会低估内部多次反射的总逃逸量，需要把 `escape` 也拆成前向/返回两束。
- 折射阴影与 GI 边界仍未考虑散射介质：介质只影响直射的透射与这份反射瓣，环境光与其它物体看到的仍然是表面。
- 双通量是各向同性、平面平行、无界面反射耦合的近似；`g != 0`（各向异性散射）仍被 `MediumScattering::new` 拒绝，体积内多次散射需要随机游走或扩散近似，不在本轮。

#### 17.7.75 L31：介质反射瓣的逐通道反射率（2026-12-31）

§17.7.74 把介质散射的反射出口补上时，把三通道的板反射率折成了一个标量（三通道算术平均），并在限制里写明“掠射或强吸收介质里 R、G、B 差得远时会丢色”。红铜玻璃、带色蜡、氧化过的玉石都落在这个区间：同一块板的红端反射率可以是蓝端的数倍，而平均之后只剩一个灰值。本轮把这一项升成逐通道。

##### 17.7.75.1 三处同源改动

| 层 | 改动 |
| --- | --- |
| CPU | `interface_medium_reflection_beam` 返回 `[f32; 3]`，逐通道 `R_c · cos_l / π · t_v · t_l`；累加处按通道乘 `beam · illuminance · visibility` |
| WGSL | `prism_layer_medium_reflection` 返回 `vec3<f32>`，新增单通道 helper `medium_reflection_channel`，三个通道走同一条表达式 |
| 生成器 | 反射项带类型标记：薄膜使镜像瓣成为 `vec3`，介质瓣恒为 `vec3`；只要有一项是向量，标量项显式 `vec3<f32>(…)` 广播 |

`cos_l / π` 与 `t_v · t_l` 仍是三通道共享的标量，只有板反射率逐通道：能量界不变（每通道 `R <= 1`，响应仍低于 `1/π`），互易性也不变（板内余弦仍是几何均值 `sqrt(cos_v · cos_l)`）。

生成器的类型标记是这次唯一需要小心的形状：旧的求和对 `f32 + vec3` 不受约束，只是因为此前要么全标量、要么全向量（薄膜）。加入介质瓣后，`rough + 无薄膜 + 散射` 会拼出 `layer_rr + layer_mrefl`，被 naga 直接拒。现在的规则是“先标记、再广播”，且不散射、不薄膜的栈一个 token 都不变——`scattering_free_stacks_keep_their_transport_bytes` 的 19799 / 26953 / 34022 B 与 `sheen`/glint 的 hash pin 全部保持。

##### 17.7.75.2 证据

| 项 | 结果 |
| --- | --- |
| GPU 对拍 `physical_gpu_scattering_media_match_cpu_two_flux_media` | **1 passed / 0 failed / 1458 filtered**，158.38 s；`max_rel = 6.291149e-4`、`max_abs = 1.7356873e-2` |
| 对拍诊断 `moved` | 2l_mixed 5.9873e-3（首层无散射）、2l_both 6.975174e-3、3l_middle 4.691541e-3 |
| 对拍覆盖面 | 三条用例的介质吸收都是 `[0.1, 0.3, 0.7]`，即**逐通道**路径本身被 GPU 验证过 |
| `-p prism_render_shading --lib layered` | 77 passed / 0 failed / 1 ignored（基线 76 + 1 个新用例） |
| `-p prism_render_material --lib` | **1157 passed / 0 failed**（含 `directional_codegen` 64、stub 漂移检查新增 `medium_reflection_channel`） |
| CPU 新用例 `medium_reflection_lobe_carries_the_chromatic_reflectance` | 灰介质三通道逐位相等；`[0.2, 2.0, 6.0]` 吸收下 `R_red > R_green > R_blue`，且极差 > 均值的 10% |
| CPU 能量界/互易 | `medium_reflection_lobe_is_energy_bounded_and_reciprocal` 改为逐通道断言，`R ∈ [0, 1)`、`BRDF` 交换误差 ≤ `1e-5·scale` |

`max_abs` 从 8.98e-3 涨到 1.74e-2 是可解释的：同一份吸收在逐通道瓣下蓝端反射率本就更高，绝对误差随被比较的量一起变大；门禁判据是相对误差与夹具自己的量级比较，实测 `6.29e-4`。

##### 17.7.75.3 仍未完成

- `escape`（内部回返的逃逸份额）仍按“非弹性即前向”的老假设分配，只有束与这枚瓣用了两束；这会让高反照率厚介质低估内部多次反射的总逃逸，已单列为后续任务。
- 反射瓣仍是各向同性漫反射形状（只有幅度逐通道），没有方向性的背散射分布；真实乳浊介质在掠射角的背散射峰不在模型内。
- 折射阴影、GI 与屏幕历史仍不看介质，只有直射路径消费这两束。

#### 17.7.76 L31（二）：介质内部回返的两束记账（2026-12-31）

§17.7.74 引入双通量后，半球求积表只把“单向透射”当作唯一的出口：逃逸量记 `(1 - ρ) · T`，回返量记 `ρ · T²`，其中 `ρ` 是该余弦上的界面内反射率、`T` 是板的正向透射。这个记账在 `R ≈ 0`（纯吸收）时完全正确，但散射板**会向后回答**：反向份额 `R` 会重新打到同一个界面上，界面以 `ρ` 把它再反射回板内，板又以 `R` 反射一次……这条链就是 `R · ρ` 的几何级数。

丢掉这条链的后果不是“略微偏小”，而是两个出口之和不再等于总能量：高反照率厚介质上 `R` 可以到 0.7、界面 `ρ` 到 0.3，`1 / (1 - 0.21) ≈ 1.27`，即逃逸被低估约 27%，其余能量既没被吸收也没离开，凭空消失。

#### 17.7.76.1 三处同源

| 位置 | 改动 |
| --- | --- |
| `pkg/prism_render_shading/src/layered.rs` 的 `medium_series` | 新增纯函数 `(1 - (back · reflection).clamp(0, 0.999)).max(1e-3)`，`back == 0` 时返回**恰好** `1.0` |
| 同上 `layer_optics` 的 `accumulate` | 逐通道取 `back = medium_two_flux(...).1[channel]`（散射为 0 时不取值），回返与逃逸都除以 `medium_series(back, reflection)` |
| 同上 `layer_optics` 的 profile 表 | 多内部弹射的剖面同样除以该级数，保证剖面与两个出口不打架 |
| `pkg/prism_render_material/src/directional_codegen/transport.rs` | 散射时多发一行 `layer_qar = prism_layer_medium_two_flux(...).y` 与 `layer_qser = max(1 - min(qar · refq, 0.999), 1e-3)`，`layer_ol_p`/`layer_ol_rfv`/`layer_ol_escv` 三条累加式除以 `layer_qser`；无散射时**一行都不发**，token 流与字节保持不变 |

只改这三个消费点，`medium_two_flux` 本身、反射出口瓣、作者侧与资产格式都不动。

#### 17.7.76.2 退化与守恒

* `back == 0`（纯吸收层）：级数恰为 `1.0`，除法是恒等运算，历史位级结果不变（字节 pin 19799 / 26953 / 34022 B、哈希 pin 全部保持）。
* `back · ρ → 1`（掠射 + 高反照率）：分母被 `.max(1e-3)` 兜住，最多放大 1000 倍；此时 `1 - ρ` 与 `T` 本身都已接近 0，乘积仍在能量界内。
* 两个出口之和在 `albedo ∈ {0.5, 0.8, 0.95} × τ ∈ {1, 3, 5} × roughness ∈ {0, 0.4}` 网格上逐通道 `≤ 1 + 1e-4`，回返量 `< 0.999`。
* 全内反射被正确保留：`eta = 1.5` 的临界角以下的单元 `ρ = 1`，`1 - ρ = 0`，级数放大不起作用——测试用“真空板逃逸 > 玻璃板逃逸”把这条钉住。

#### 17.7.76.3 证据

| 检查 | 结果 |
| --- | --- |
| `-p prism_render_shading --lib layered` | **78 passed / 0 failed / 1 ignored**（新增 `medium_escape_books_the_slab_series_on_both_outlets`） |
| `-p prism_render_material --lib` | **1157 passed / 0 failed**（`directional_codegen` 64，含三条字节与哈希 pin） |
| GPU 对拍 `physical_gpu_scattering_media_match_cpu_two_flux_media` | **1 passed / 0 failed，179.31 s**，`max_rel = 6.3081045e-4`、`max_abs = 2.2109985e-2`；`moved` 2l_mixed 9.88245e-3、2l_both 1.0803223e-2、3l_middle 4.730463e-3（改动前 1.014e-2 / 9.995e-3 / 1.305e-3，说明求积表确实被两侧同时改动，不是死代码） |

#### 17.7.76.4 仍未完成

1. 级数是“逐余弦的标量板”近似，没有把界面反射后的方向变化重新分配；掠射与强粗糙界面上仍是近似档。
2. 各向异性散射 `g != 0` 仍被 IR 拒绝，级数无法体现前向/背向散射的方向性。
3. 反射出口瓣（§17.7.75）与求积表的逃逸是两套独立记账，尚未在总能量上做联合归一化。

#### 17.7.77 L32：各向异性散射的 delta 缩放（2026-12-31）

##### 17.7.77.1 从硬拒到 delta 缩放

L25 把 `g != 0` 直接拒绝（`UnsupportedScatteringAnisotropy`），理由是“双通量只有各向同性闭式解”。
本轮先量后裁：把 `g` 真正接进 `pkg/prism_render_architecture` 的 HG 参考游走（`SlabMediumConfig::anisotropy`），
在 20 000 walks、法向入射、NonReflecting 界面的条件下比较四种候选缩放（`f = sigma_s (1 - g)`、
`both = sigma_t (1 - g)`、`half = sigma_s sqrt(1 - g)` 与不缩放）：

| `g` | albedo | `tau` | 参考 `T` | identity | `f` | `both` | `half` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6 | 0.5 | 1 | 0.53573 | −26.2% | **−6.1%** | +27.1% | −14.9% |
| 0.6 | 0.5 | 3 | 0.13408 | −48.5% | **−2.4%** | +147.1% | — |
| 0.6 | 0.8 | 1 | 0.70069 | −36.5% | **−11.9%** | −0.4% | — |
| 0.6 | 0.8 | 3 | 0.29884 | −58.2% | **−12.9%** | +29.9% | — |
| 0.6 | 0.95 | 3 | 0.50859 | — | −23.1% | — | — |
| 0.9 | 0.8 | 3 | 0.47650 | −73.8% | **−7.8%** | — | — |
| −0.6 | 0.8 | 3 | — | −5.5%…+18.7% | −20.8%…−50.6% | — | — |

裁决：采用**仅前向**的 `sigma_s_eff = sigma_s * (1 - max(g, 0))`。物理依据是 `g` 份额的碰撞不改变方向、
不该计入扩散；`both` 把吸收也一起缩短，在低反照率下高出参考 289%，`half` 系统性低估。
`g <= 0` 保持不缩放：后向散射的 identity 误差本身落在 −5.5%…+18.7%，而缩放反而更差。

##### 17.7.77.2 四层落地

| 层 | 改动 |
| --- | --- |
| IR | `MAX_MEDIUM_ANISOTROPY = 0.99`；`MediumScattering::new` 接受 `|g| <= 0.99`，`forward_scattering()` 给出烘焙值 |
| 生成器 | `layer_sct{i}` 字面量与绑定槽都写 `forward_scattering()`，`g = 0` 时逐位不变 |
| CPU | `Op::Layer.scattering` 构造即用 `forward_scattering()`，求积表、双通量、反射瓣、级数自动同源 |
| 作者 | `LayerParameter::MediumAnisotropy`（`ALL` 17 项、静态、范围 `[-0.99, 0.99]`），XML 仅在 `g != 0` 时写出 |

`g` 本身仍进 program hash（`0xF6` 标记里同时写 `sigma_s` 与 `g`），所以
`MediumScattering::new(0.4, 0.6)` 与 `isotropic(0.4)` 不共享 hash、却共享同一份发射源码——
这正是“只有有效系数进入寄存器”的可见证据。

##### 17.7.77.3 作者侧与不可信输入

`medium_anisotropy` 依附于 `medium_scattering`：无散射介质时设它返回
`LayerStackError::InvalidValue { reason: "medium anisotropy needs a scattering medium on the layer" }`，
而不是静默空操作；文档里带 `medium_anisotropy` 却没有 `medium_scattering` 报 `MalformedDocument`。
`medium_anisotropy` 只在 `g != 0` 时写出，因此所有各向同性文档字节不变。

##### 17.7.77.4 证据

| 项 | 结果 |
| --- | --- |
| `medium_anisotropy_delta_scaling_tracks_the_walk` | 三格参考对拍，`f` 相对误差 ≤ 35%，且误差小于 identity；前向层 `escape` 大于同系数各向同性层 |
| `medium_anisotropy_round_trips_only_on_scattering_layers` | 无散射拒绝、`g = 0` 不写 input、`g = 0.6` 进 XML 且 hash 移动、去散射恢复原 hash |
| `physical_gpu_scattering_media_match_cpu_two_flux_media` | 新增 `2l_forward`（`sigma_s 0.5, g 0.6`）用例；GPU 与 CPU 同源，且与 `isotropic(0.2)` 的孪生栈逐通道差 < `1e-6`、hash 不同 |
| 全量 | `prism_render_material` 1157/0、`prism_render_shading --lib layered` 79/0、authoring 285/0、editor 148/0 |

##### 17.7.77.5 仍未完成

1. `g < 0` 仍是不缩放近似（后向散射的误差只做了记录，未建模）。
2. 反射瓣的 `R` 仍是同一次 delta 缩放的结果，没有对相函数做矩匹配。
3. delta 缩放对强吸收 + 强前向（`a <= 0.5, g >= 0.9`）没有单独的证据表。

#### 17.7.78 L33：光谱采样的非负基（2026-12-31）

##### 17.7.78.1 问题：蓝端靠有符号外推

L17 的薄膜光谱采样器沿用了 L16 的 photopic 配方：采样波长取 `y_bar` CDF 的四分位（`[513.6374, 545.77795, 572.97986, 609.2595]`），权重取白校准后的 `hero_weight` 并用 `PERFECT_DIFFUSE_WHITE_LINEAR_SRGB` 归一。这个配方有两个结构性问题：

1. **四个采样点全在 514–609 nm**，覆盖不到 450–490 nm 的蓝端。蓝通道只能靠权重外推得到，因此 R 通道权重含负值（`[-0.35191885, -0.07437742, 0.29885197, 1.1274443]`），B 通道权重也含负值（`[-0.06424607, 0.43282834, 0.39199224, 0.23942551]`）。
2. **有符号组合会越界**：低次数下无法保证“逐波长 `R + T = 1`”在重建后仍然 `R + T = 1`，`spectral_film_channels` 只能用 `clamp(0, 1)` 兜底。兜底一旦触发，物理上成对的两束就被单侧截断，能量守恒只能近似。

##### 17.7.78.2 候选实测：换成非负 Riemann 权重还不够

先试“只把权重换成非负的观测 Riemann 和、采样点仍用原配方”，以及若干均匀铺开的候选波长集。探针把 7 个薄膜 × 3 个入射角 × 3 通道与 95 点参考积分对比，取最差通道误差（`worst` 越小越好，overshoot 恒为 0）：

| 波长集 | 权重配方 | `worst` | 最差点 |
| --- | --- | --- | --- |
| photopic 分位 | 有符号（L17 现状） | 0.080684 | `ior=2 d=200 cos=1` 蓝 |
| photopic 分位 | Riemann 非负 | 0.111178 | `ior=2.35 d=700 cos=0.6` 蓝 |
| 380–780 四等分 | Riemann 非负 | 0.100280 | `ior=2.35 d=700 cos=0.3` 蓝 |
| 400–700 四等分 | Riemann 非负 | 0.124279 | `ior=2.35 d=700 cos=1` 绿 |
| 450–660 四等分 | Riemann 非负 | 0.105872 | `ior=2.35 d=700 cos=1` 绿 |
| 430–670 四等分 | Riemann 非负 | 0.135665 | `ior=2.35 d=700 cos=1` 绿 |
| 460–670 四等分 | Riemann 非负 | 0.083262 | `ior=2.35 d=700 cos=1` 蓝 |
| 440–700 四等分 | Riemann 非负 | 0.132282 | `ior=2.35 d=700 cos=0.6` 蓝 |

结论：**单纯把权重变非负会损失 3–25% 精度**——最好的非负 Riemann 组合（0.083262）也只是与有符号现状（0.080684）持平略差。要让非负基真正胜出，必须让权重是“为这套观测优化过的最优凸组合”，而不是在固定波长上直接抄观测值。

##### 17.7.78.3 拟合：单纯形上的贪心选点

于是把“非负 `w`、`sum w = 1`”写成约束，直接对观测算子做最小二乘：

1. **目标**：对测试谱 `s` 和通道 `c`，目标是归一化观测响应 `integral(x_bar_c * s) / integral(x_bar_c)`——平坦谱在三个通道上都映射到 1，正好对应“白必须是白”。
2. **测试谱**：平坦谱 + 40 nm 步长 / `sigma = 45 nm` 高斯 + 80 nm 步长 / `sigma = 22 nm` 高斯，共 21 条，覆盖可见光波段的平滑变化族。
3. **拟合**：逐通道最小化测试谱上的最差误差，`w >= 0`、`sum w = 1`；投影梯度（400 步，步长 `0.02 / basis_len`）后接精确单纯形投影。
4. **选点**：5 nm 网格上贪心前向选择，从 545 nm 起，每步加入使最差误差下降最多的波长。

贪心过程（基上最差误差）：`+470 nm → 0.434822`、`+600 nm → 0.276136`、`+450 nm → 0.144793`，得到 **`[450.0, 470.0, 545.0, 600.0]`**。拟合权重（每通道和为 1、全非负）：

```text
R [0.12782533, 0.048829753, 0.25635564, 0.56698924]
G [0.055726662, 0.086002804, 0.45589736, 0.40237314]
B [0.5201777, 0.40122184, 0.039907735, 0.038692664]
```

同一套薄膜集上的表现：**`worst = 0.062391`**（`ior=2 d=200 cos=0.6` 红通道），比有符号现状的 `0.080684` 低约 23%；且因为是凸组合，重建值只可能在 `[0, 1]` 内的舍入范围内越界。

##### 17.7.78.4 落地

* `pkg/prism_render_material/src/spectral.rs`：
  * `SPECTRAL_FILM_WAVELENGTHS_NM = [450.0, 470.0, 545.0, 600.0]`；
  * `SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB` 换成上表的拟合值；
  * 新增 `pub fn spectral_film_basis_fit() -> ([f32; 4], [[f32; 4]; 3])`：把目标、测试谱、投影梯度、单纯形投影与贪心选择写成生产代码，常量因此是**可重生成的**而不是抄写的；
  * 原 `spectral_film_bake::<N>()` 保留，文档改为“photopic 分位配方（历史与 hero 采样用的等能量划分）”，不再是 shipped 常量的生成器；
  * `spectral_film_channels` 的文档改写：clamp 从“采样误差兜底”降级为“防御性”，因为非负凸组合只剩舍入误差。
* 生成器（`directional_codegen/transport.rs`）不变：它本来就把 `SPECTRAL_FILM_*` 作为编译期数据烘焙进 `layer_film_wl / layer_film_wr / layer_film_wg / layer_film_wb` 四个寄存器，所以 CPU 与 WGSL 仍然逐位同源，只是数字换了。
* 测试改动：
  * `spectral_film_bake_reproduces_the_shared_constants` → `photopic_bake_is_the_documented_recipe`：把旧配方（波长、权重、`wavelength_from_cdf` 分位反演）钉成本地常量逐位断言，并显式断言“这配方带负权重”——保留历史证据而不是删掉；
  * 新增 `spectral_film_basis_fit_reproduces_the_shipped_constants`：重跑拟合、逐位断言波长、权重量纲 `1e-6` 内、全非负、每通道和为 1，并断言薄膜集最差 `<= 0.065`；
  * `film_spectrum_selector_changes_the_number`：两模式分离度确实变窄（`cos = 0.6` 处 `0.0855`，旧基是 `0.245` 量级），断言改为“每个入射角都 `> 0.05`，最差与最好之间至少一处 `> 0.10`”，并把原因写进注释；
  * `spectral_filmed_stacks_validate_and_stay_inside_the_budget`：发射寄存器的期望值从 `spectral_film_bake()` 改为 `spectral_film_basis_fit()`。

##### 17.7.78.5 证据

| 检查 | 结果 |
| --- | --- |
| `prism_render_material --lib` | **1158 passed / 0 failed** |
| `prism_render_shading --lib layered` | **79 passed / 0 failed / 2 ignored** |
| `prism_render_shading --lib spectral`（过滤） | 5 passed / 0 failed |
| `spectral_film_basis_fit_reproduces_the_shipped_constants` | 拟合复现常量，权重非负、通道和为 1、薄膜集最差 `<= 0.065` |
| `photopic_bake_is_the_documented_recipe` | 旧配方逐位钉住，且仍带负权重 |
| `physical_gpu_spectral_filmed_layers_match_cpu_sampler` | **1 passed / 181.37 s**，`tested=4 max_abs=7.12e-4 max_rel=6.55e-4` |
| GPU 模式分离度（同用例打印） | `coarse_film separation=0.109538`、`strong_dispersion_film separation=1.806174` |

##### 17.7.78.6 仍未完成

1. **两模式的分离度变窄**：非负基更接近三通道平均，`film_spectrum_selector_changes_the_number` 的阈值被迫下调。模式选择的收益因此变小——这是精度换约束的直接代价，需要在使用侧（是否值得多付 4 次 Airy）重新权衡。
2. 四采样基对 `< 5 nm` 的窄带方波仍然不足（继承 §8.73 的结论），本轮没有改成更多采样，因为 5 个采样会顶到 64 KiB 预算。
3. 光谱模式仍没有运行期性能测量（WGSL 体积已记录，耗时未测）。
4. 基是全局一套，没有按材质族（例如纯金属反射 vs 介质透射）自适应选点。

#### 17.7.79 L34：分层 CPU 求值的成本实测与量级门禁（2026-12-31）

##### 17.7.79.1 为什么现在测

L5 起一直在文档里写“CPU 计划仍 `8^N` 展开”，但从来没有数字。这条成本是隐性的：所有 GPU 对拍、参考对拍、验证门禁都要跑 CPU 求值，一旦它悄悄变慢，整套证据链的时间成本就一起涨。本轮把它测出来、写成表，并加一条只抓“量级级”退化的看门测试。

##### 17.7.79.2 实测（未优化 test profile，2000 次采样）

仪器 `probe_layered_cpu_cost`（`pkg/prism_render_shading/src/layered/tests.rs`，`#[ignore]`，`-- --ignored --nocapture`）固定视角、只变化光源方向，分别测 `prepare`（一次）与每次采样：

| 层数 | 作用域数 | 介质 | 光谱模式 | `prepare` | 每次采样 |
| --- | --- | --- | --- | --- | --- |
| 2 | 73 | 无 | 三通道 | 730 µs | **195 µs** |
| 2 | 73 | 膜 1.38/180nm | 三通道 | 557 µs | **255 µs** |
| 2 | 73 | 膜 1.38/180nm | 光谱 | 611 µs | **579 µs** |
| 3 | 585 | 无 | 三通道 | 1356 µs | **2458 µs** |
| 3 | 585 | 膜 1.38/180nm | 三通道 | 1645 µs | **1911 µs** |
| 3 | 585 | 膜 1.38/180nm | 光谱 | 2179 µs | **3737 µs** |
| 4 | 4681 | 无 | 三通道 | 10314 µs | **21468 µs** |
| 4 | 4681 | 膜 1.38/180nm | 三通道 | 19141 µs | **21338 µs** |

三个结论：

1. **成本随深度指数增长**：2 → 3 → 4 层是 `195 µs → 2.5 ms → 21 ms`，每加一层约 `10×`，与 `8^N` 作用域展开一致。CPU 求值只能做参考与验证，不能做实时路径，实时路径是生成 WGSL 的那条。
2. **光谱模式约 `2×`**：`579/255 = 2.27`（2 层）、`3737/1911 = 1.96`（3 层）。这正是“每界面 4 次标量 Airy”的预期代价，也说明光谱模式在 CPU 侧应当只用于对拍。
3. **`prepare` 不是免费项**：4 层 `prepare` 已到 `19 ms`，而它每个视角只做一次；GPU 路径把同一份求积表放在着色器里编译期展开，这才是能实时的那一半。

##### 17.7.79.3 量级门禁（优化档实测见 §17.7.85）

`layered_cpu_cost_stays_within_the_recorded_envelope`（同一文件，非 `#[ignore]`）用 32/16/8 次采样跑 2/3/4 层，断言每次采样的墙钟时间不超过 `5 ms / 50 ms / 500 ms`：

* 上界是记录值的 10–25 倍，只为了抓“复杂度或常数突然翻一个量级”，不抓几个百分点的漂移；
* 数字取自未优化 test profile，换机器、换 profile 都不会误报；
* 4 层用例只跑 8 次采样（约 170 ms），整套门禁总耗时约 0.2 s，加进 `layered` 套件没有可感知代价。

##### 17.7.79.4 仍未完成

1. 没有 release-profile 数字。优化后的真实成本未知，`~10×`/层的关系应当在 release 下复核。
2. 没有剪枝。许多作用域的累计束权重已经低于可忽略阈值，按权剪枝可以显著降低深层成本，但会破坏与 GPU 的逐位对拍，需要先定义“有界误差”的验收方式。
3. 没有把 `prepare` 与采样拆到独立的基准任务，`cargo bench` 尚未接入这些仪器。

#### 17.7.80 L35：薄膜界面的多次散射增益逐通道化（2026-12-31）

##### 17.7.80.1 问题

L15 把薄膜接进实时路径时，界面反射率只在**方向瓣**上逐通道（Airy 的 `reflectance` 是 vec3），而层的光学表——半球漫反射率 `diffuse_reflectance`、内部回返 `return_factor`、逃逸 `escape`、16 节点回返剖面——仍然是标量，用的是**不含薄膜**的裸 Fresnel。后果是：强色散薄膜下的多次散射能量不带色，金色漆面、薄膜包覆的金属看上去“瓣是有色的、补光是无色的”。

##### 17.7.80.2 改了哪四处

| 位置 | 之前 | 现在 |
| --- | --- | --- |
| CPU `layer_optics` 的 `reflectance` 闭包 | 返回 `f32`（裸 Fresnel 或粗糙内部积分） | 光滑有膜界面返回 `[f32;3]`（Airy 逐通道），其余把标量广播到三通道 |
| CPU `LayerOptics::diffuse_reflectance` | `f32` | `[f32;3]` |
| GPU `emit_optics_block` | 标量求积（`layer_ol_e0: f32`、`layer_ol_df: array<f32>`） | 只要**任一层**有膜，整段求积切到逐通道（`vec3<f32>`），并额外烘焙 `layer_ofin/ofior/ofnm/olf` 四个逐层数组 |
| GPU `emit_static_albedo` | `vec3<f32>(layer_ol_df[slot])` | 有膜时直接用 `layer_ol_df[slot]`（vec3） |

有膜时的求积内层新增两行：

```wgsl
let layer_orfq=prism_layer_film_reflectance(layer_oe*layer_ofin[layer_oi],layer_ofin[layer_oi],layer_ofior[layer_oi],layer_ofnm[layer_oi],layer_qc);
let layer_orq=select(vec3<f32>(layer_refq),layer_orfq,layer_olf[layer_oi]>0.5);
```

`layer_olf` 只有“**光滑**有膜界面”是 `1.0`：粗糙有膜没有闭式逐通道积分，仍是标量广播（已写入限制）。薄膜是**无损耗**的，所以从层内看还是从层外看反射率相同，求积用 `eta*layer_ofin`（层内）与 `layer_ofin`（层外）这一对绝对折射率即可。

##### 17.7.80.3 字节与兼容性

* 无膜栈：文本与字节**完全不变**（`layer_ol_df` 仍是 `array<f32>`、`e0` 仍是标量），pin 保持 `19799/26953/34022 B`。
* 有膜栈：`20250/27452/34590 B`（原 `19777/26937/34033`，`+473/+515/+557 B`），pin 已更新并注明移动原因。
* 光谱模式：求积的增益上色**固定用三通道 Airy**（`prism_layer_film_reflectance`），传输族仍全部是 `_spectral`。理由是同一次求积要跑 32 步 × 4 波长 × 每次 `prepare`，为此多付四倍代价只换来二阶色差；测试把这条例外钉成“每个有膜界面恰好一次”。

##### 17.7.80.4 证据

| 检查 | 结果 |
| --- | --- |
| `cargo test -p prism_render_material --lib` | **1158 passed / 0 failed** |
| `cargo test -p prism_render_shading --lib layered` | **81 passed / 0 failed / 3 ignored** |
| `filmed_interfaces_tint_the_hemisphere_tables_that_feed_the_gain` | 裸层三通道 `to_bits` 全等；`(1.38,180nm)` 与 `(2.35,700nm)` 的 `diffuse_reflectance`、`return_factor` 通道极差都 `> 1e-3`，且都落在既有 clamp 内 |
| 有膜 slab 解析对拍 | 判据从“用裸 Fresnel 的内部回返积分”改为 `internal_return_film`（同一 4096 步求积但取 Airy 反射率）。改前实测偏低 1.6–1.8%（`0.1274 vs 0.1297`、`0.1257 vs 0.1277`），改后对 5e-3 判据通过 |
| `zero_thickness_film_matches_the_bare_interface` | 通过：零厚度膜与裸界面逐位一致，证明求积侧的膜反射率没有把 `eta` 配对搞反 |

##### 17.7.80.5 仍未完成

1. **粗糙有膜**界面的逐通道求积未做（没有闭式解，需要预计算二维表）。
2. 光谱模式的增益上色仍是三通道近似（见 17.7.80.3）。
3. GPU 侧数值复核已补：`physical_gpu_filmed_layers_match_cpu_interference_response` 在可编译窗口跑通（`1 passed / 0 failed`，740.08 s，`[film] tested=12 max_abs=0.003877 max_rel=0.009842`）。响应通道仍受 3e-3 的绝对判据约束，`max_abs` 来自半精度 HDR 通道（该通道的判据是 `max(target*1e-3, ROUGH_HDR_TOLERANCE)`）。

#### 17.7.81 L36：图视图与介质视图的删层（2026-12-31）

##### 17.7.81.1 为什么把删除放进这两个视图

L26 把图视图做成“看结构与成本、重排层”的地方，L27 补了邻层插入，于是唯一还留在层列表里的结构操作就是删除。可一个正在读 `graph:` 行或介质行的人，要删掉刚看明白的那一层却得先切回层列表——视图的语义因此不完整。本轮给图视图与介质视图各加一个删除动作，作用对象是**当前选中层**，与两个视图已有的选择行同源。

##### 17.7.81.2 契约

| 项 | 行为 |
| --- | --- |
| 动作键 | `material:view:graph:delete`、`material:view:medium:delete`（同一个 `Action::GraphDelete`） |
| 无选中 | 只写状态 `error: select a layer in the graph view before deleting it`，不动文档 |
| 会清空栈 | 拒绝：`error: cannot delete layer <id>: a stack keeps at least one layer`，不动文档、不动 revision、不置 dirty |
| 正常删除 | 走 workbench 的 `remove_layer`（revision +1、置 dirty、已记录的验证标 stale、进 undo 历史），然后选中相邻层（优先下方，末层时取上方） |
| 状态串 | `deleted layer <id>, selected <neighbour> (revision <n>)`；邻居选择失败时退化为 `deleted layer <id> (revision <n>)` |
| 视图 | 删除后仍停在本视图——它是编辑，不是视图切换 |

“栈至少留一层”是一条面板策略，不是 `LayerStack` 的新约束：`remove_layer` 本身允许删到空，但空栈没有可编译的顶层，发布与验证门禁都会挡下来，与其让用户走到那种状态再报错，不如在删除时就说清楚。

##### 17.7.81.3 证据

| 检查 | 结果 |
| --- | --- |
| `cargo test -p prism_editor_app --lib` | **154 passed / 0 failed**（基线 152，+2） |
| `material_panel_deletes_a_layer_from_the_graph_view_and_keeps_the_neighbour` | 无选中被拒且 revision 不变；删 `coat` 后栈只剩 `base`、revision +1、dirty、邻居被选中、状态串带 revision；undo 后 `coat` 回到栈顶 |
| `material_panel_refuses_to_empty_the_stack` | 单层栈在介质视图删除被拒，状态串如上，revision 不变、不置 dirty、文档快照不变 |
| 按钮可达性 | 删除按钮追加在图视图既有的重排行（`Move up`/`Move down` 之后，68 px），工具栏与其它行位置不变 |

##### 17.7.81.4 介质视图的重排

同一轮把重排也补进介质视图：`material:view:medium:up` / `material:view:medium:down` 与图视图的 `Move up` / `Move down` 走同一个 `Action::GraphUp`/`GraphDown`，因此同样经过 workbench 的 `move_layer`（revision +1、dirty、stale、undo），同样保留层身份。两个视图的“未选中”提示统一成 `error: select a layer before moving it`——原来写死“in the graph view”，从介质视图触发时会误导。

顺序本身是栈属性而非图属性，所以这条补的是**入口**而不是语义：不存在“图视图里的顺序”和“介质视图里的顺序”两种顺序。

##### 17.7.81.5 仍未完成

1. 删除不提供“删除并复制到剪贴板”之类的补偿动作，只有 undo。
2. 发布仍是两个文件的暂存提交，没有目录级原子性（见 §18.33）。
3. 两个视图都只重排一层，没有“移到顶部/底部”的快捷动作。

#### 17.7.82 L36（二）：把发布做成目录级事务（2026-12-31）

##### 17.7.82.1 为什么两个文件不够

L29 把发布改成“先写两个临时文件、再依次 rename、失败回滚第一个”的两阶段提交。这能在**同一次发布内**避免半成品，但读者看到的是共享目录里的两个名字：`smooth.xml` 与 `smooth.publish.json`。两次 rename 之间必然存在“新 xml + 旧 manifest”的窗口，而任何按名字轮询的外部消费者都可能正好读到它。文件系统没有“两个文件一起原子替换”的原语，唯一能做到的是**让它们共处一个可整体替换的单位**。

##### 17.7.82.2 新布局

```
<publish dir>/
  smooth/               <- 包目录，一次 rename 换入
    stack.xml
    publish.json
```

* `MaterialPublishOutcome::Published.dir` 现在指向**包目录**（`<dir>/<stem>/`），状态行同步变化。
* 清单里的 `xml_file` / `manifest_file` 改记为包内名字 `stack.xml` / `publish.json`，常量 `PUBLISH_XML_FILE`、`PUBLISH_MANIFEST_FILE` 导出给测试与外部工具复用。
* 提交顺序：① 在 `<dir>/.<stem>.staging/` 里写全两个文件并 `fsync`（失败即清理 staging，目录不变）；② 若旧包存在，先 `rename` 到 `.<stem>.trash`；③ `rename` staging → `<stem>`；④ 删除 trash 并 `fsync` 父目录。任一步失败都不会留下“新旧混合”的包：②失败时 staging 清理、旧包未动；③失败时把 trash 换回原位。

##### 17.7.82.3 失败路径的测试怎么改

原来的失败注入是“用目录占住 manifest 文件名，让第二个 rename 失败”。换成包布局后这条注入不再有效（manifest 在 staging 目录内），改为**用文件占住 staging 目录名**（`dir/.smooth.staging` 是个文件）→ `create_dir` 失败 → 发布报错，且断言父目录只剩 `[".smooth.staging", "smooth"]`、旧包里 `["publish.json", "stack.xml"]` 完整。这比原来更严格：失败发生在任何 swap 之前，旧包连“回滚”都不需要。

##### 17.7.82.4 证据

| 检查 | 结果 |
| --- | --- |
| `cargo test -p prism_editor_app --lib` | **155 passed / 0 failed** |
| `cargo test -p prism_editor_app --lib publish` | **11 passed / 0 failed** |
| 幂等覆写 | 第二次发布后父目录仍只有 `["smooth"]`、包内仍恰两个文件 |
| 失败注入 | 见 17.7.82.3，旧包完整、临时文件只剩人为占位 |
| XML 一致性 | 包内 `stack.xml` 与 `material:save-xml` 的导出逐字节相同 |

##### 17.7.82.5 仍未完成

1. 包目录名仍由栈名派生（`publish_file_stem`），改名会导致“换了目录但旧包残留”，没有清理策略。
2. 没有 `trash` 的崩溃恢复：进程在 ② 与 ③ 之间死掉会留下 `.<stem>.trash`，下次发布把它当垃圾删掉是对的，但没有日志。
3. 发布清单仍未记录包内文件的校验和，消费者只能信任目录原子性。

#### 17.7.83 L37：粗糙有膜界面的增益着色（2026-12-31）

17.7.80 把薄膜接进了“层的半球求积表”，但只在**光滑**界面上精确：光滑界面的反射率就是 Airy 响应，可以逐通道替换裸 Fresnel；**粗糙**界面的反射率是内部 GGX 积分 `∫ D·G·F·cos_h/(cos_i·cos_nh) dω`，没有闭式逐通道解，所以那一版对粗糙有膜界面仍然广播标量，出现“高光瓣有色、补光与多次散射无色”的错配。本节把这条缝按可解释的近似补上。

17.7.83.1 近似（四处同源）

| 位置 | 改动 |
| --- | --- |
| CPU `layer_optics` 的 `reflectance` 闭包 | 先算裸反射率 `bare = clamp(1 - interface_beam(max(cos,1e-6), 1/eta))`；有膜且光滑 → 直接返回 Airy（精确）；有膜且粗糙 → 返回 `rough_internal_reflectance(...) · clamp(airy/bare, 0, 8)`；无膜保持原样 |
| 生效条件 | 只有当 `bare > 0.02` 时才取比值。超过临界角界面已是全反射镜，薄膜无法再给它着色，此时退回标量积分 |
| GPU `emit_optics_block` | 仅当存在“有膜且粗糙”的界面时才多发一个 `layer_oft` 标志数组与一段三选：`layer_orq = select(select(vec3(refq), vec3(refq)*layer_ort, oft>0.5 && orb>0.02), layer_orfq, olf>0.5)`，其中 `layer_ort = clamp(orfq/max(vec3(orb), 1e-6), 0, 8)` |
| 文本形态 | 无膜栈、以及“只有光滑膜”的栈都不会出现 `layer_oft` / `layer_orb` / `layer_ort`，字节与上一版逐字节一致 |

比值取在**宏观余弦**上，是这条近似唯一的自由参数：它假设薄膜对粗糙界面的影响可以用“同一入射角下 Airy 与裸菲涅尔的功率比”代表。物理上这相当于把微观半程向量的扰动视为对膜相位的平均，而不是对每一次微面反射单独积分 Airy——后者需要二维（角度 × 波长）表，见 17.7.83.5。

17.7.83.2 退化的精确性

* **零厚度膜**：`airy == bare`，比值恒为 1，粗糙栈的三张表逐位不变（测试用 `to_bits` 断言 `diffuse_reflectance` 三通道全等）。
* **无膜**：`chromatic` 为假或标志全零，走的仍是历史标量文本。
* **光谱模式**：层的求积表刻意仍用**三通道**上色（32 步 × 每步 4 次 Airy 的代价换二阶色差，见 17.7.80.5 ③），所以比值也只在三通道上算。

17.7.83.3 字节与哈希（默认模式）

| 层数 | 上一版 | 本版 | 差值 |
| --- | --- | --- | --- |
| 2 | 20250 B | 20591 B | +341 |
| 3 | 27452 B | 27797 B | +345 |
| 4 | 34590 B | 34939 B | +349 |

固定夹具（每个界面 roughness 0.5 / 0.35，膜 1.38 / 180 nm）的 transport 哈希随之更新为 `4556983755250292336 / 8221735300209097778 / 16548538029197109423`，绑定体哈希 `12306502334582908002 / 2847563286728659366 / 353630991147604188`。无膜栈 `19799 / 26953 / 34022 B` 与全部哈希一枚不动。

17.7.83.4 证据

| 检查 | 结果 |
| --- | --- |
| `cargo test -p prism_render_material --lib` | **1158 passed / 0 failed** |
| `cargo test -p prism_render_shading --lib layered` | **82 passed / 0 failed / 3 ignored** |
| 生成器形状 | 粗糙有膜栈在静态与绑定两条路径都出现 `layer_oft`、`layer_orb`、`layer_ort`、`layer_oft[layer_oi]>0.5`，并通过 naga 30 解析与校验 |
| 光滑膜栈 | 两条路径都**不**出现 `layer_oft`（不为紧凑性付字节） |
| 零厚度膜 | 粗糙栈 `diffuse_reflectance` 三通道 `to_bits` 与无膜栈全等 |
| 色散着色 | 粗糙 0.4 + 膜 `(1.38,180)`/`(2.35,700)` 的 `escape` 与 `return_factor` 通道极差 `> 1e-3` 且在 clamp 内 |
| GPU 对拍 `physical_gpu_filmed_layers_match_cpu_interference_response` | **1 passed / 0 failed，469.58 s**，`[film] tested=12 max_abs=0.000921 max_rel=0.000858`（L35 时为 `0.003877 / 0.009842`） |

17.7.83.5 仍未完成

1. 比值是宏观余弦上的单点近似：垂直入射到掠射之间没有中间采样，强色散膜（`2.35 / 700 nm`）的相位随角度快速变化时仍会与逐微面 Airy 积分有偏差，未量化。
2. 光谱模式下的粗糙有膜界面仍是三通道着色，与方向瓣的四波长采样不同源。
3. 临界角以内 `bare <= 0.02` 的窄带被整体排除，掠射端存在一档不连续（虽然两侧都是“接近全反射”，绝对差小但非零）。
4. 比值只按宏观余弦取一次，逐微面 Airy 积分的偏差仍未量化（GPU 对拍证明两侧同源，不证明逼近真值）。

#### 17.7.84 L38：全部不可信输入面的统一模糊语料（2026-12-31）

L12 硬化了层栈 XML，L18/L22 硬化了状态绑定文档，L28 硬化了预设清单，但它们各自只覆盖自己的解析器。本节把这三个入口放进同一个确定性语料，让“新增一种输入”时至少有一个地方会替它做越界与畸形检查。

17.7.84.1 语料形状

| 输入 | 覆盖内容 | 变异 |
| --- | --- | --- |
| 层栈 XML | 薄膜（`film_ior` / `film_thickness`）、绒面（`sheen_weight` / `sheen_roughness`）、glint（`glint_density` / `glint_scale`）、各向异性与旋转、`normal_variance`、`medium_scattering`、`film_spectrum="spectral"`、层身份 | 位翻转、截断、片段复制、插入 `<`、删除字节，1–4 次/例，600 例 |
| 状态绑定 XML | 三种状态 kind、静态与动态目标、`RuntimeOverrideWins` 优先级、层身份寻址 | 同上，400 例 |
| 预设清单 | 表头、6 条目录项、层数对账 | 同上，400 例 |

固定种子 `0x5eed_0c0f_1234_5678`。每一次解析都在 `catch_unwind` 里执行，因此**任何 panic 都会带着原始文档报出来**，而不是让进程静默崩掉。

17.7.84.2 断言的三条不变量

1. **不 panic**：解析、以及对解析结果的再次序列化，都不得 panic。
2. **接受即可往返**：凡是 `Ok` 的文档，`to_xml()` 必须成功，且再解析后序列化结果逐字节相同（幂等）。
3. **必须真的拒收**：每个语料至少有一条变异被拒，否则这条测试什么都没证明。实测层栈 `19 / 581`、状态绑定 `6 / 394`、清单 `38 / 362`（接受/拒收）。

17.7.84.3 上限在边界两侧

| 守卫 | 断言 |
| --- | --- |
| `MAX_LAYER_STACK_XML_BYTES = 1_048_576` | 恰好 +1 字节被拒，错误串含 `max_xml_bytes` |
| `MAX_LAYER_STACK_XML_DEPTH = 32` | 33 层未知元素被拒，错误串含 `max_xml_depth` |
| `MAX_LAYER_STACK_LAYERS = 128` | 128 层可插入，第 129 层被拒，错误串含 `max_layers` |
| `MAX_STATE_BINDINGS = 64` | 第 65 条被拒，`code() == "too_many_bindings"` |
| `MAX_STATE_BINDINGS_XML_BYTES = 1_048_576` | +1 字节被拒，`code() == "byte_limit"`，错误串含具体上限值 |

守卫名进断言是有意的：改名会让测试失败，而不是让一条被悄悄放宽的守卫继续通过。

17.7.84.4 版本门与“两个入口允许不同”

* 版本 1 的状态绑定文档（按层序寻址）必须**显式失败**并指向迁移入口；`from_xml_with_legacy_indices` 是唯一把它搬到层身份上的路径，测试同时验证迁移后的绑定指向同一层身份。
* `ThinFilm::new(4.5, ..)` 被接受而 `set_parameter(FilmIor, 4.5)` 被拒：几何构造器只要求物理可表示，`1.0..=4.0` 是**作者侧文档范围**。测试把这条差异写成断言，避免以后有人把它当成 bug 修掉。
* 被拒的编辑不得改动文档：断言 `to_xml()` 前后逐字节相同。

17.7.84.5 仍未完成

1. 语料是**字节级**变异，没有生成“结构合法但语义矛盾”的文档（例如绑定指向不存在的层身份、薄膜厚度为 0 却声明了膜）。
2. 未覆盖编辑器侧的发布清单（`publish.json` 的读者在 `prism_editor_app`，本轮没有跨 crate 断言）。
3. 未接入 cargo-fuzz/libFuzzer 的覆盖率引导，仍靠固定种子的手写变异。

#### 17.7.85 L39：分层 CPU 求值的优化档实测（2026-12-31）

§17.7.79 记的是**未优化的 test profile**。那组数字（4 层每采样 21 ms）常被误读成“分层求值不可用”，所以本节补上 `--release` 的同一探针输出，并把两者的比值写清楚。

17.7.85.1 同一探针、两个 profile

`probe_layered_cpu_cost`（`#[ignore]`）用同一套栈（每层 `layered_rough_interface(1.0, 1.45, 0.35, ..)` + `medium([0.1,0.2,0.3], 0.5)`），2 000 次采样。

| 层数 | 模式 | test profile 采样 | release 采样 | 加速 | release prepare |
| --- | --- | --- | --- | --- | --- |
| 2 | 无膜三通道 | 195 µs | **60.1 µs** | 3.24× | 142 µs |
| 2 | 膜三通道 | 255 µs | **52.1 µs** | 4.90× | 107 µs |
| 2 | 膜光谱 | 579 µs | **62.0 µs** | 9.34× | 243 µs |
| 3 | 无膜三通道 | 2458 µs | **599.0 µs** | 4.10× | 1823 µs |
| 3 | 膜三通道 | 1911 µs | **314.6 µs** | 6.07× | 354 µs |
| 3 | 膜光谱 | 3737 µs | **805.6 µs** | 4.64× | 376 µs |
| 4 | 无膜三通道 | 21468 µs | **3926.1 µs** | 5.47× | 7595 µs |
| 4 | 膜三通道 | 21338 µs | **5449.2 µs** | 3.92× | 1751 µs |
| 4 | 膜光谱 | — | **6332.3 µs** | — | 6986 µs |

（4 层膜光谱在 test profile 下超时未跑完，故只有 release 值。）

17.7.85.2 结论

1. **优化档把每一格都拉到 3–9 倍**，其中光谱模式的 2 层栈收益最大（9.3×）——它的热循环里最多标量 Airy 调用，正是优化器最吃得下的形状。
2. 但**量级没有改变**：4 层仍是毫秒级（3.9–6.3 ms/采样）。这与 `8^N` 的展开量（2/3/4 层 = 73/585/4681 作用域）一致，属于设计成本，不是“忘了优化”。
3. 因此生产采样必须走 GPU（`directional_codegen` 的循环体：8 次迭代而不是 8 份展开），CPU 分层求值只作为**验证与作者预览**路径。§17.7.79 的量级门禁（5 ms / 50 ms / 500 ms 每采样）继续按 test profile 留 4–20 倍余量，不因 release 数字收紧——门禁跑在 CI 的 debug 构建上。
4. `prepare` 在 release 下仍是**毫秒到十毫秒**（4 层 7.6 ms），所以“按层栈预热一次、之后复用”才是正确用法；每次采样重新 `compile` 会把成本放大一个量级。

17.7.85.3 尾部（同机第二次运行的 P50/P95/P99，纳秒/采样）

探针现在同时打印分位数（`[layered-cost-tail]`），2000 次采样排序后取 p50/p95/p99/max：

| 层数 | 模式 | p50 | p95 | p99 | max | p99/p50 |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 无膜 | 24.3 µs | 60.7 µs | 130.6 µs | 1.19 ms | 5.4× |
| 2 | 膜三通道 | 28.4 µs | 93.8 µs | 244.8 µs | 1.17 ms | 8.6× |
| 2 | 膜光谱 | 36.9 µs | 133.5 µs | 319.8 µs | 3.04 ms | 8.7× |
| 3 | 无膜 | 198.2 µs | 698.5 µs | 1382.8 µs | 3.42 ms | 7.0× |
| 3 | 膜三通道 | 257.0 µs | 1093.1 µs | 2185.5 µs | 5.58 ms | 8.5× |
| 4 | 无膜 | 1.90 ms | 3.84 ms | 5.14 ms | 33.8 ms | 2.7× |
| 4 | 膜三通道 | 2.21 ms | 4.13 ms | 6.54 ms | 119.5 ms | 3.0× |
| 4 | 膜光谱 | 3.29 ms | 6.77 ms | 10.03 ms | 55.5 ms | 3.0× |

两条读法：

1. **均值本身就在抖**：同一份 release 二进制、同一栈，2 层无膜两次运行分别是 60.1 µs 与 33.5 µs（p50 24.3 µs）。这台机器上常年有其他会话在并行构建，绝对数字只能当量级用，别拿来做回归阈值。
2. **尾部是机器噪声，不是数据相关分支**：p99/p50 在 2–3 层是 5–9 倍，max 又比 p99 高一个数量级，而 `evaluate_direct` 的路径长度只由作用域数量决定（同一栈内所有采样走同样的分支）。所以尾部来自调度/缓存争用，若要真正的分位数门禁，必须在独占机器上跑。

17.7.85.4 仍未完成

1. 没有和 GPU 侧 pass 端到端对比（需要主帧 readback 才能给出“同一像素多少毫秒”）。
2. 未做按权剪枝：粗糙度恰为 0 的界面仍按 8 瓣展开，`8^N` 里有一部分是恒为零的瓣。
3. 分位数没有门禁（只在文档里），因为本机无法排除其他会话的干扰。

#### 17.7.86 L40：把发布包的清单变成可读数据（2026-12-31）

§17.7.82 把发布做成了目录级事务，但产物一直**只有写没有读**：`publish.json` 是谁都不消费的副产物。本节给它一个读者，并把“清单可以骗人、栈本身不能”作为契约写进代码。

17.7.86.1 新接口

| 项 | 形状 |
| --- | --- |
| `MaterialPublishedPackage` | `material`、`revision`、`validation_status`、`film_spectrum`、`medium_model`、`decision`、`program_hash: Option<u64>`、`xml_bytes` |
| `read_published_package(dir)` | 读 `<dir>/publish.json` 与 `<dir>/stack.xml`，只做**不需要重编译**的交叉校验 |
| `MaterialLayerStackPanel::open_package(dir)` | 打开包：解析栈 → 换入工作台 → 清空验证/状态/时间轴 → 重编译并比对清单里的 `program_hash` |
| 动作键 | `material:package:open`（用已配置的发布目录）、`material:package:open:<dir>`（显式目录） |

17.7.86.2 清单是数据，栈是真相

1. **版本先于字段**：`version != 1` 直接拒绝，报 `unsupported publish manifest version 9 (expected 1)`，不会先解析半个文件再报错。
2. **字节数对账**：`xml_bytes` 必须等于 `stack.xml` 的真实长度，否则报 `<path> holds 1344 bytes but publish.json declares 1343`——这一条能在不解栈的情况下抓住“打包后被改过”的包。
3. **字段不许重名**：读函数返回某个键的**全部**出现；出现两次即报 `names the "revision" field more than once`。手改清单时“取第一个”等于悄悄选择信任哪个哈希，这里明确拒绝。
4. **哈希只看重编译**：清单里的 `program_hash` 只是被记录的主张，`open_package` 用当前 profile 重编译后比对，状态行给出 `hash ok` / `hash mismatch: manifest A, recompiled B` / `hash unverified`（没有可编译程序）/ `hash not recorded`（清单里是 `null`）。
5. **不一致也允许打开**：只有上述结构性问题才是错误；哈希不一致只写进状态行。理由是“包漂移了”恰恰是操作者最需要看进去的现场，拒绝打开会让人无从取证。

17.7.86.3 证据

| 检查 | 结果 |
| --- | --- |
| `cargo test -p prism_editor_app --lib` | **157 passed / 0 failed**（原 155 + 新增 2） |
| `material_panel_opens_the_package_it_published` | 发布 → 读清单（八个字段逐项对账，`program_hash` 等于发布时的 `preview.program.hash()`）→ 新面板 `material:package:open` → 状态 `opened package smooth rev 0 (hash ok)`、revision 0、不脏、验证被清空、`publish_dir` 指向包目录 |
| `material_panel_rejects_a_package_that_does_not_match_its_manifest` | 栈 XML 多一个换行 → 报 `declares`；清单里 `revision` 重复 → 报 `more than once`；`version` 改 9 → 报 `unsupported publish manifest version 9` |

17.7.86.4 清单读取改为结构化扫描（同日修订）

最初版本是行级扫描，依赖 `publish_manifest` 的排版（每字段一行）。这留下三个真实风险：别的工具把清单压成一行就解析失败；`layered_costs` 里的某个资源标签恰好与顶层字段同名时会“串味”；截断的文件可能被读成“缺字段”而不是“文件坏了”。

现在读的是**结构**而不是行：

1. 顶层对象逐成员扫描，字符串支持 `\\ \" \n \r \t` 五种转义，其它转义明确报错而不是猜；
2. 值可以是字符串、数字、`null`，也可以是嵌套对象/数组——嵌套内容**整体跳过**，因此 `layered_costs` 里的键永远不会顶替顶层字段；
3. 冒号/花括号/引号缺失、嵌套未闭合、对象后还有内容，都报带字节偏移的具体错误。

新增测试 `material_panel_reads_a_reformatted_manifest_without_trusting_layout` 覆盖三件事：清单压成一行仍与原文解析出同样的八字段；`layered_costs` 里注入 `"revision": 7, "material": "shadow"` 后顶层 `revision` 仍是 0、`material` 仍是 `smooth`；去掉末尾 `}` 后报错而不是给出半个包。

17.7.86.5 把成本表读回来（同日第二修订）

打开包时不再丢掉清单里的成本表：解析器把 `layered_costs` 的每个成员记成 `(label, 原始 JSON 片段)`，`MaterialPublishedPackage::recorded_costs` 暴露它，打开状态行列出资源名。

刻意只保留**标签与原始片段**，不把 `observation`/`value`/`budget`/`limit` 展平：

1. 展平就要重新定义“哪个数字算值”，而清单里的数字是发布时的**主张**，不是当前测量；
2. 保留原文让读者能一眼看出包记了什么，也让“面板显示的成本”和“当前预览的成本”天然可区分——前者来自文件，后者来自重编译；
3. 状态行只列标签（`recorded costs: transport operations, …`），避免一行塞进五段 JSON。

新增断言：真实发布包的 `recorded_costs` 恰好是 `LAYERED_COST_RESOURCES` 的五个标签且顺序一致，每个值都是对象片段（以 `{` 开头）。

17.7.86.6 仍未完成

1. ~~没有按钮~~（同日第三修订已补）：工具栏 `Publish | Report | Presets | Open`，宽度 64 px，与其它工具栏按钮同排——900 px 布局测试扩展为逐个断言四个按钮可点击且仍在工具栏所在行，因此补按钮没有把任何正文行挤下去。仍**没有目录选择器**：`Open` 使用面板已配置的发布目录，换目录仍要靠 `material:publish:<dir>` 或 `material:package:open:<dir>`。
2. 成本表只进状态行，没有进图视图的逐行展示；也无法与当前重编译的成本对照（需要把两侧同标签并排）。
3. 解析器只服务于这一个形状（顶层标量 + 一层成本表），不是通用 JSON 实现；数组内的同类字段不会被发现，若清单改成数组承载多材质，需要先改这里。

### 17.8 核心分层之后的次时代升级路线

> **定位**：本节是本次重构完成后的正式增强路线，不替代 L0–L3 核心交付，也不把远期能力写成当前已实现。核心分层完成后，优先提升多尺度真实感、复杂介质、时空稳定性和生产可验证性，而不是无上限增加节点数量。

#### 17.8.1 多尺度微表面与方向性外观

材质表面拆成微观、介观和宏观三个尺度：微表面负责 BRDF 统计，介观层负责划痕/拉丝/织物纤维，宏观层负责几何或视差。粗糙度、法线和各向异性必须共享方向和 footprint；使用 Toksvig、LEAN、VNDF 或等价统计模型控制远距离高光闪烁。首批覆盖拉丝金属、汽车漆、皮革和织物，并为每类提供白炉、掠射角、运动和 mip 稳定性门禁。

#### 17.8.2 薄膜、干涉与可选光谱路径

在 RGB OpenPBR 主路径上增加可选高端路径：薄膜干涉、虹彩、阳极氧化、油膜、珍珠漆、色散和波长相关吸收。实时采用经参考验证的近似，路径追踪/离线参考可使用 hero-wavelength 或光谱采样；光谱模式不得改变普通材质的 ABI、默认 shader 变体或移动/Web 快路径。

#### 17.8.3 分层介质与体积传输

在表面层之后扩展介质栈：厚玻璃、冰、水、蜡、玉石、皮肤和半透明材料需要统一管理进出界面、IOR、吸收、散射、内部多次反射、折射阴影和 GI。介质栈必须与透明队列、阴影、路径追踪和屏幕历史共享边界语义。厚介质、体积散射和嵌套折射属于独立能力档，不能以表面 `Layer` 或 alpha 混合冒充完成。

#### 17.8.4 状态、损伤与几何联动

提供统一的可回放材质状态图，支持湿润、积水、结冰、融化、氧化、污染、温度、划痕和磨损。状态需可烘焙、网络同步、撤销和确定性重放。剥落、腐蚀、切割和断面不仅改变颜色，还可联动微位移、视差、遮蔽、露底层和边缘厚度；与虚拟几何/高精度几何的材质边界保持连续。

#### 17.8.5 高级实时采样与时空重建

复杂层、反射、透射、薄膜和 glint 使用可解释的 blue-noise/Sobol 采样、按层采样预算、材质响应 history 和 reactive mask。history 必须以表面身份、层拓扑、资源 generation、法线/运动变化为失效条件，禁止未经重投影的屏幕坐标作为稳定随机种子。分别测试噪声、闪烁、鬼影、层切换、VT miss 和动态状态变化。

#### 17.8.6 GPU 驱动的材质编译与调度

以规范拓扑、资源布局、能力和编译器版本聚类材质，自动生成 archetype/permutation；热门变体预热，冷门变体异步编译，请求合并并设置 PSO、编译队列、显存和每帧分派上限。按波前、纹理布局和光学复杂度分桶，但不按单个像素隐式砍层。运行时必须报告实际闭包成本、纹理读取、寄存器/溢出、波前分歧、缓存命中和首次显示成本。

#### 17.8.7 材质自动验证与作者工具

材质编辑器提供图、层、介质栈三种视图，显示每层反射/透射/吸收贡献、编译成本、显存和平台能力；无法归约为单块 OpenPBR 时给出明确解释。资产提交自动生成白炉、掠射、透射、能量、NaN、闪烁和实时/参考对拍报告，并定位层序、法线、IOR、吸收或采样误差。预览必须使用目标运行时产物，禁止编辑器专用近似掩盖生产问题。

#### 17.8.8 升级优先级与完成边界

1. **第一优先级**：多尺度微表面、时空采样稳定性、自动参考验证；它们直接改善现有分层的画质和可靠性。
2. **第二优先级**：薄膜/干涉和状态/损伤/几何联动；服务汽车漆、金属、皮革、磨损和环境变化。
3. **第三优先级**：分层介质、体积传输、折射阴影和 GI 一致性；复杂度最高，单独设能力等级。
4. **第四优先级**：可选光谱、复杂 glint、纤维和离线高保真能力；不阻塞核心 RGB 实时路径。

这些增强必须分别通过画质、时序、性能、安全和跨后端门禁。神经材质或更多自定义节点不是优先项；在缺少稳定的多尺度模型、介质语义和自动验证前，不以增加表达自由度替代基础质量。



## 18. 2026-11-12 当前 code-truth（不改写历史）

本节只覆盖当前工作树的材质切片状态；历史路线图、旧验证快照和旧结论保留原样。当前 checkout 的 `HEAD` 为 `6d3cbaeaac1e`（后续只更新跨模块重构文档），材质功能边界以 `45bc1af6ab`（`test(material): capture production frame timing`）及其工作树改动为准；本节按当前工作树源码和最新证据记录，不把未重新运行的旧二进制结果当作当前通过证据。

### 已完成的局部切片

- **Surface encode 材质/VT 消费**：`surface_encode.wesl` 已绑定 material headers、parameters、texture rows 和 VT page table/config/atlas/sampler；通过 `sample_texture_slot`、`fold_material_texel` 生成 UV0、footprint、tangent angle 和 sampled material planes。canonical UV1 location 4 已支持真实 `Float32x2` 输入；缺失时由 queue/bin admission 显式 alias UV0，但 UV1 的主帧全链路 parity 仍未验收。
- **Material-VT frame 资源生命周期**：生产入口已捕获 material/execution snapshot、active VT lease、publication generation，并构造同代 `MaterialFrameSnapshotBundle`；frame graph 已声明 texture rows、VT page table/config/atlas 的 import/read 依赖。
- **原理化分层核心**：coat/base Fresnel 能量耦合及 coat darkening 已有 CPU/WESL/GPU 局部实现和门禁；这不是“待重写公式”，但不是实时主链全组合 parity。
- **Path-traced reference 基础**：`reference_pt/openpbr.rs` 已有 base/EON、metallic/specular、transmission、coat、sheen、subsurface、thin-film/iridescence、glint、路径传输及五类 proposal 混合 `sample/pdf`；现有独立 OpenPBR/reference adapter CPU 切片已通过记录的定向测试。该项不是 clearcoat-only 占位。
- **当前 CPU/source 复验**：composite contract **19/19**、reference adapter **24/24**、texture semantic/fold **22/22** 通过；这些是 CPU/source 门禁，不等于真实 GPU 主帧 readback 或 realtime↔reference image parity。

### 部分完成

- **Native composite**：group 2 已绑定同代 material headers/parameters、texture rows、VT page/config/atlas/sampler；bindless 设备再绑定 direct texture/sampler arrays 与 generation table。composite 执行 SurfaceIdentity admission、builtin Lit/Unlit/有限 NPR/MaskBlend 与 finite fail-closed，并在 shade time 重新 fold 完整 `SampledMaterial`，而不是只消费 compact sampled planes。Surface Identity pass 先写每像素 16-word identity，composite 在同一个 physical `surface_identity_buffer` 上原位覆盖为 16-word response；没有独立 response storage allocation/binding。该接线已通过 CPU/source contract，但默认主帧真实 GPU readback 与全组合 parity 仍未完成。
- **GI evaluator**：已有生产 `prepare_with_material_evaluator`、trace 后 evaluator dispatch、candidate 依赖、texture rows/VT bind group、shader-side VT sampling/代际校验和完整 page-table allocation 校验；相关 evaluator CPU/契约测试已达到 22 项通过。bindless 路径绑定 direct texture heap，non-bindless 路径使用 VT/portable atlas；本轮还修复了 evaluator record 到 candidate 的 20-word/5-`vec4` stride 错位，并把 OpenPBR semantic fixture 接成真实 `trace → evaluator → candidate` 多 ray 链。实际材质响应仍限有限 texture semantic 与受限 builtin/组合，注册/MaskBlend/Lit 组合和硬件 readback parity 尚未闭合。
- **MaterialX/authoring**：MaterialX typed values、文档级结构、nested graph/interface/output、扩展纯数值 operator、canonical `author_node`、graph-scoped image/normalmap、procedural/VT artifact 和 runtime response seam 已有 CPU/契约门禁；reference authoring 的 terminal resolver 已收敛为 schema-aware `(ClosureSchemaId, content_hash)`，不再保留 hash-only 旧 API 或默认别名回退。完整 MaterialX vocabulary、任意图 shade-time 语义、编辑器集成和 GPU/full-frame artifact→response/reference parity 仍未完成。

### 仍未完成

- 默认 Native 主 render pass 的完整 material extraction → Surface encode → response/composite → HDR 输出 GPU readback，以及与 CPU golden 的全帧 parity；当前 Unlit 与 builtin Lit fixture 已有真实 Metal 纵向切片，但仍不等于完整主链 parity。
- 完整 Lit/registered/MaskBlend/channel/domain 组合、完整 texture semantic/VT resolver、真实动态通道和真实材质提取/打包；UV1 的主帧全链路 parity 仍未验收。
- GI evaluator 的生产 dispatch 调度和多 hit evaluator → candidate 消费链已接线；仍缺真实硬件 dispatch/readback 与 CPU oracle parity，以及其对完整材质响应的覆盖。当前严格门禁因无 physical adapter 未取得新增 GPU 证据。
- realtime GPU 与 path-traced reference 的图像级 parity、真实场景级生产 integrator 组合、GPU/backend/cross-adapter parity；当前 Native composite 受限纵向切片已有成功硬件 readback，但受限 realtime↔reference parity fixture 仍未闭合。P2-h 的独立 reference closure、adapter 和固定多 bounce CPU golden 已实现，不再列为占位。
- 完整 MaterialX 图/编辑器闭环，以及性能 P50/P95/P99 和多适配器证据。

### 仍需的完整验收入口（局部 Native GPU 切片已通过）

```sh
# CPU/source contract first; this is not GPU parity.
cargo test -p prism_render_app --lib composite_contract_tests -- --nocapture

# Native composite/GBuffer slice; its passing result is local evidence only.
PRISM_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p prism_render_app --lib physical_gpu_surface_encode_gbuffer_readback_and_composite_close_the_contract -- --nocapture

# GI trace -> material evaluator -> candidate slice; do not infer full-frame parity from it.
PRISM_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p prism_render_app --lib physical_gpu_offscreen_host_graph_traces_builds_gi_and_composites -- --nocapture

# Native non-empty scene reaches composite HDR; still a vertical slice, not the full frame.
PRISM_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p prism_render_app --lib native_scene_mesh_reaches_composite_hdr_on_a_gpu -- --nocapture

# Builtin Lit response vertical slice; still not the full material matrix.
PRISM_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p prism_render_app --lib native_scene_mesh_lit_response_reaches_composite_hdr_on_a_gpu -- --nocapture
```

上述命令分别覆盖 CPU/source、GI evaluator、builtin Unlit 和 builtin Lit 的局部证据；Unlit 与 Lit
命令已在 Apple M2/Metal 上各通过 **1/1**，但仍不是默认主帧全组合 parity。完整主帧、GI 全材质
组合、realtime↔reference 图像对拍和性能门禁仍需独立证据。

### 18.2 2026-11-11 当前工作树更正

本节覆盖 §18 的两处过期描述，保留历史记录。当前 Surface encode 已完成 canonical UV1
输入：真实 `Float32x2` UV1 使用 location 4；没有第二 UV 集时，queue/bin admission 将 UV0
以显式同 offset alias 到 location 4，shader 的 footprint、VT demand、normal-map taps 统一
消费该输入。故 UV1 不再列为“尚未实现”；剩余项是 UV1 进入默认主帧后的全帧 GPU/CPU golden
parity，而不是顶点 ABI 缺失。

当前 GI evaluator 的 texture 资源也已形成两条明确路径：bindless 绑定 direct texture heap
与 generation table，non-bindless 通过已发布 VT/portable atlas 采样并拒绝 direct heap；
registered response 已有经校验的生产 link seam，并由 evaluator/composite 的 linked pipeline
消费。仍未完成的是完整 semantic/lobe/channel/domain 消费、所有 registered response 的生产
覆盖、完整 OpenPBR 组合、GPU readback/CPU oracle parity，以及实时与 path-traced reference
的图像级对拍。上述实现范围不能升级为“材质重构完成”。

---

## 附录 B：术语速查
- **一条线**：作者→烘焙→运行只有一条管线、一个 über 模型族；没有"固定深度 slab 线"与"不计数 über 线"的二分。
- **无全局硬顶**：没有 `MAX_LOBE/MAX_TEXTURE/MAX_DEPTH/MAX_LAYER` 等人为天花板；界靠每材质编译期静态特化。
- **开放 über**：lobe 词汇表可扩展、参数块变长，瓣集按材质声明，不受固定 7 瓣约束。
- **每材质静态特化**：按 lobe_mask 编译掉用不到的瓣（无损）；代价是编译期常量，不是运行时逐像素预算。
- **无塌缩降级**：降级只改输入（纹理 mip/VT）与采样质量，不改 BSDF 瓣集；取代有损的瓣/层塌缩与 per-pixel 裁剪。
- **纹理空间分层混合**：层栈在烘焙期按遮罩逐纹素 lerp 同参数化 über（无损，任意层数），运行时不留图。Frostbite 模型。
- **高光抗锯齿**：Toksvig/LEAN，把法线细节丢失转成等效 roughness，远处不闪烁。
- **置换治理**：内容哈希去重 + archetype 聚类 + 按需异步编译 + 全瓣 über 回退，用来吸收"无界"带来的 permutation 成本。
- **双线对拍**：CPU 金标准 + WESL GPU twin 双线对拍（布局逐字节、算术 ≤1 ULP；这是测试双线，刻意保留）。
- **OpenPBR Surface**：ASWF/Adobe/Autodesk 2024 统一 PBR 作者 + BSDF 规范（base/specular/coat/fuzz/subsurface/transmission/emission/thin_film/geometry 分组）。Prism 运行时 über 的权威参数化，现 7 瓣是其子集，缺口加法补齐。
- **四线正交**：PBR/NPR/混合/自定义不是四条管线，而是同一条 OpenPBR über 上由 `Illumination` 轴 + `render_class` + `custom_program` 选择的四种响应模式；共享解包/分类/降级/对拍。
- **补瓣加法**：开放词汇表下，新物理瓣 = 新 mask 位 + 变长字段 + 静态置换，不影响老材质、不加全局硬顶。thin_film 虹彩是首个示例。
- **NPR_FACE 私有瓣**：OpenPBR（纯物理）之外的 Prism NPR 专用瓣（SDF 面阴影），由 Stylized 线消费，与 OpenPBR 物理瓣同块共存。
- **OpenPBR 超集**：Prism über = OpenPBR Surface（全字段）∪ NPR_FACE 私有瓣 ∪ 开放词汇表后续瓣；关掉扩展即退化为纯 OpenPBR（§4.4/§4.5）。
- **合规门禁**：对纯 OpenPBR 子集材质，Prism 响应与 OpenPBR 参考实现 furnace/定向光字节对拍，进 CI，证明"真超集"（§4.5）。
- **私有位区 / 位段隔离**：`LobeMask` 分规范核心区（OpenPBR）与扩展区（NPR_FACE/开放瓣），位段互不重叠，解包按区路由（§4.5）。
- **向下投影**：`project_to_openpbr`，把含扩展瓣的 über 有损投影为合法纯 OpenPBR 参数块，用于外部导出（§4.5）。
- **运行时动态通道**：烘焙静态 über 之外的少量（≤4）解析式动态轴（wetness/snow/damage/dissolve），运行时调制既有字段，确定性可对拍（§17.1）。
- **原理化分层**：coat/base 按 Fresnel 透射做能量耦合（非瓣求和）+ coat 吸收变暗，进 furnace 守恒门禁（§17.2）。
- **光谱提升**：hero-wavelength 光谱采样，仅 RT twin / 离线参考，作色散/薄膜高保真对拍基准，实时主线仍 RGB（§17.3）。
- **随机单瓣采样**：贵瓣按 blue-noise 概率选单瓣求值 + TAA 收敛；降采样质量而非塌缩瓣集（§17.4）。
- **自描述 schema / PCM 单一声明源**：把每字段的名/类型/位宽/位区/打包偏移/置换 key/消费步骤/合法谓词数据化为唯一声明源，Rust 解包·WESL 解包/分类/采样·CPU 金标准·调试视图·文档·合规谓词六处产物全部编译期 codegen；双线字节一致从"手工维护"升为"同源生成的构造性结果"，运行时零反射（§17.5）。
- **PCM 能力基座**：Prism Capability Model——把九类扩展点（瓣/参数通道/响应模式/传递重映射/缓存量/数据提供者/降级策略/作者节点/合成 pass）统一成同一套声明式能力契约；超集加瓣只是其中一类；全部烘焙期单态化、运行时零分发（§5）。
- **扩展点 kind**：PCM 中一类可注册能力的类别，各有类型化 hook 签名与 §8.5 落点，由 manifest 的 `kind` 字段指定（§5）。
- **核心自举 / dogfood**：OpenPBR 核心瓣本身也注册为 `KHR` 命名空间能力，代码无“核心 vs 扩展”特判，仅以命名空间/稳定级/位区区分（§5.1）。
- **能力协商 capability**：manifest 声明 `requires_caps`，烘焙/加载期与平台 caps 协商；required 不满足报错、used 不满足优雅降级（§5.3）。
- **命名空间与晋升**：`namespace` 为 manifest 的独立可变字段——`KHR`（规范核心）/`EXT`（跨厂）/`PRISM`（本体私有）/`X_studio`（工作室私有）；晋升 `X_studio→EXT→KHR` 只翻字段，不改 `uid`/`registry_slot` 身份与位区（§5.4）。
- **响应模式注册化**：步骤2 分类类数从封闭四值 `Illumination` 升级为注册驱动的烘焙期固定表（唯一动热路径项，§5.2）。
- **作者迭代闭环 / 可观测性**：热重载 + über 回退 PSO 的零卡顿迭代、内建确定性调试视图（lobe_mask / 置换 / 缓存 / 波前 / furnace 残差）、验证门禁前移、代价可观测；对所有 PCM kind 一视同仁自动继承，不逐 kind 手写工具（§4.6）。
- **行为作者三档 / 受限 Rust 瓣**：自定义瓣行为分三档——① 节点图组合已验证原语（覆盖 ~95%，无新金标准）→ ② **受限 Rust 子集**经 `proc-macro` 生成 WESL 孪生（CPU 金标准即原生 Rust，零转译，`golden="auto"`）→ ③ 裸 WESL + 手写金标准逃生口（`golden="none"`）；取代早期"受限 DSL"，不自造语言；② 为受检子集（禁 heap/dyn/递归/无界循环），浮点确定性靠两侧共享 `no_std` 数学库（§5.4.1）。
- **编辑器渲染插件 / 打包即烘焙**：渲染插件在**编辑器运行时**动态加载 / 热重载，**打包即单态化烘焙**成出货运行时的静态零 dispatch 特化；插件不随出货、只烘产物进包；编辑器预览与出货**同源一份 WESL**（WYSIWYG），双线门禁落在打包口；插件边界即**信任边界**（签名 / wasm 沙箱 + CI 字节对拍）（§5.4.2）。

### 17.9 材质实例与参数覆盖体系

> **目标**：将“材质图/编译拓扑”和“材质实例/运行时状态”彻底分离。基础材质决定光学结构和 shader permutation；实例只覆盖经过声明、校验和版本化的参数与资源，不因每次实例修改生成新的程序变体。

#### 17.9.1 两级资产模型

- **MaterialDefinition**：保存作者图、OpenPBR/Prism 闭包、`Layer`/`Mix` 拓扑、静态开关、资源布局和编译产物身份。改变光学拓扑、闭包种类、响应模式或静态采样策略时，生成新的 definition revision。
- **MaterialInstance**：引用一个 definition，只覆盖允许的参数槽、纹理引用、动态通道和状态值。实例不得添加节点、改变层序、改变闭包类型或绕过 definition 的安全/性能契约。
- **InstanceOverrideSchema**：由 schema/PCM 生成，声明字段类型、单位、颜色空间、合法范围、可否动态更新、是否影响 permutation、是否允许网络同步和所需失效范围。未声明的字段拒绝写入，不使用静默默认值吞错。

#### 17.9.2 覆盖和编译规则

1. 颜色、粗糙度、IOR、厚度、湿润、损伤、溶解、纹理和层权重等常量或动态值可作为实例覆盖，但必须遵守字段的物理范围和层语义。
2. 实例覆盖不生成新的 shader permutation；只有改变拓扑、闭包、响应模式、静态分支或绑定布局的修改才触发 definition 编译。
3. 参数使用内容哈希和 definition revision 组织 GPU 上传与 DDC 缓存；实例句柄、运行时地址和设备指针不得进入持久化编译键。
4. 同一 definition 的实例采用结构化数组/批量上传和 GPU-driven indirection；资源布局一致的实例可合批，资源代际或能力不一致时显式拆桶。
5. 参数变更在帧边界以 generation/revision 原子发布；飞行帧继续持有旧快照，禁止新旧 definition、纹理和 VT page 混用。

#### 17.9.3 状态、权限和生产诊断

- 编辑器显示每个实例相对 definition 的覆盖项、来源、单位、当前值、默认值和影响范围；提供“恢复 definition 默认值”和“定位产生 permutation 的字段”。
- 运行时记录 instance → definition → program/资源布局的完整链路，以及 fallback、预算超限、资源未驻留和代际失配原因。
- 网络同步和回放只传输 schema 允许的状态值、资源身份和确定性种子，不传输 GPU 地址或未验证的作者代码；服务端/工具端拒绝越界、未知版本和未授权字段。
- 批量实例化必须支持失败隔离：一个实例的坏纹理、非法参数或失效资源不能污染同 definition 的其它实例；该实例回退到上一有效快照或明确的诊断材质。

#### 17.9.4 验收门禁

至少覆盖：definition 与 instance 的 ABI/版本迁移、覆盖字段范围与颜色空间、实例修改不增 permutation、批量上传和合批、VT/纹理 generation、帧飞行热更新、设备恢复、网络回放确定性、恶意/超大实例输入，以及跨 Metal/Vulkan/DX12 的同 definition 结果和成本。性能报告应分别给出 definition 编译成本、实例上传成本、资源绑定成本和批处理收益，不能把实例数量简单折算成 shader 数量。

#### 17.9.5 CPU 定义/实例开发增量（2026-12-02）

`prism_render_material::instance` 已实现不可变定义、由 surface schema/PCM 派生的覆盖目录和
`MaterialInstanceStore`。定义引用使用稳定资产 ID/revision；程序键独立于实例 handle、GPU
地址和资源 epoch。只有声明的字段/纹理/动态通道/参数槽/种子可更新，类型、物理范围、颜色
空间、能力和网络/回放权限均先校验；未发布功能不保留隐式兼容入口，未知版本显式拒绝。

`prepare` 不修改当前 store；同一批次中的坏实例独立拒绝并携带仍有效的上一快照。`commit`
以 store owner 与 publication epoch 校验不可伪造 receipt，过期 prepare、热更、设备恢复、VT
publication 改变均不能拼接新旧资源。退休留下 generation tombstone，旧 handle 不能复活。
实例与 frame 持有定义和资源 lease；同程序实例按实际资源/能力分组，纹理代际可拆组而不改程序键。

这完成的是 CPU 实例数据与事务边界。真实资源 resolver、GPU 批量上传/indirection、
submission completion 和编辑器视图仍须接入；snapshot
分组不等于 GPU 合批，网络许可/确定性内容键也不等于网络传输或回放系统已集成。

#### 17.9.6 既有 registry 的实例事务接线（2026-12-02）

`prepare_registry` 与 `prepare_registry_with_bindings` 现在使用真实 `MaterialRegistry` 的
allocator、精确 response-plan/optical tuple 和不可变 execution catalog 做预检。显式选择可
指定合法 endpoint/permutation，但不能移用另一张图的计划；找不到精确绑定只拒绝该实例。
`commit_registry` 在写入前核对 store owner/epoch、registry identity receipt、资源上下文与
lease，然后在两个 owner 的独占借用内发布 record、动态通道、execution binding 和实例
snapshot。检查之后不再串联可能部分成功的公开 setter，也不复制整张 registry。

registry 持有最新实例 snapshot 的资源 lease 与共享 execution tables；外部发布/退休、
分配取消再重用、动态通道和执行表切换都会使准备凭据失效，包括不改变 epoch 的更新。
receipt 使用 Arc 身份防止计数绕回/ABA，版本耗尽拒绝新发布但仍允许资源退休。

这里仍只保证 CPU 原子发布。纹理/VT owner 必须同步提供权威 context；GPU 上传成功后的
帧发布、旧帧直至 completion 的保活以及设备恢复后的资源重建还没有由本接口完成。

#### 17.9.7 2026-12-02 Bevy-free Native app 编译核验

在动态光学输入增量之前，以独立临时 target 执行
`cargo check --offline -p prism_render_app --lib --jobs 1`，退出码为 0；材质库当时为
969/0，GPU crate 的 tests 已完成离线编译检查。该历史切片只证明编译一致性，当前增量与
实际硬件范围以 §17.7.12、核验文档 §8.33 为准。

生产边界为 `prism_render_app + Prism RHI + prism_render_graph`。WESL 解析器中的
`bevy_shader`/`bevy_render` canonical 名称服务 shader package 兼容解析，不构成 Bevy
Rust 运行时依赖；`legacy-bevy`、SceneRhi 和旧 direct recorder 均不作为当前验收证据。

## 18.1 2026-11-11 reference_pt / MaterialX 侧线增量

本轮只推进 path-traced reference 与 MaterialX authoring，未修改 Native render app：

- reference adapter 新增 canonical `GpuSurfaceParameters` 提取边界，显式映射 OpenPBR
  参数、`emission_color * emission_luminance`、thin-film 微米→纳米、AO/opacity/
  alpha-cutoff；measured/NPR/normal-map 缺上下文和 glint 缺 per-hit footprint 均 fail-closed。
- MaterialX image binding 使用 `graph::node` 作用域，避免不同 nodegraph 的同名 image
  串材质；受限 authoring 仍只接受已验证的 bounded vocabulary，不把未知节点转成默认值。
- `/private/tmp/prism-agent-reference-authoring` 的 check、50 个 MaterialX authoring
  integration tests 和 20 个 reference adapter 定向 tests 已通过。它们是 CPU/契约证据，
  不是 GPU、全帧或跨 backend parity。

该侧线仍不等于完整完成：MaterialX 全 vocabulary/任意图、artifact→runtime response 的
全组合图像 conformance、GPU reference renderer、实时 GPU↔reference 逐帧对拍及性能
P50/P95/P99 仍是硬门禁。

## 18.2 2026-11-11 authoring 完整收口增量

本轮只修改 `pkg/prism_render_material_authoring`、其直接 MaterialX/authoring 测试和本文档，
没有修改 Native composite/GI shader。当前 authoring 的真实闭环如下：

- `default` 与 `value` 明确区分；两者并存、默认值与连接并存、缺少嵌套 graph 外参均结构化拒绝，
  不再把缺失输入静默解释成 runtime 默认。
- 受限 procedural graph 支持 nested graph instance、interface/instance override、graph output、
  cross-graph connection、subtract lowering 和确定性 cycle 检查；纯数值
  `dotproduct`/`ifequal`/`switch` 已在 authoring evaluator 闭合，纹理/几何/BSDF 等需要
  shade-time context 的节点仍在执行边界结构化拒绝，其他 unsupported node 仍 fail-closed。
- image/normalmap/nested graph 追踪使用 `graph::node` 身份；`MaterialArtifact` 将 image source
  变成现有 VT row，并将 procedural bake 变成 VT row 前要求显式 semantic、bindless index、
  generation、sampler publication metadata。随后 `material_record` 写入同一 runtime
  `MaterialRecord` ABI、基础/可选 closure bits 和 texture rows，revision 溢出也拒绝。
- authoring 暴露独立 `ReferenceMaterial`，直接构造 architecture `reference_pt::OpenPbrMaterial`；
  texture、normal-map context、anisotropy、measured、NPR、active glint 等无法由当前 authoring
  边界表达的字段均返回结构化错误，不会被丢弃。
- `MaterialArtifact::compile_runtime_response` 同时返回现有 `MaterialRecord` 与经
  `MaterialGraph::normalize` 校验的 procedural response；无效 graph、revision 溢出、缺少
  texture/publication metadata 都结构化失败。
- 当前 crate 的 authoring/MaterialX 全量 target 为 **67 passed / 0 failed**。这是 CPU/契约证据，
  不是默认主帧 GPU readback、实时↔path-traced 图像 parity 或跨 backend 证据；这些边界仍保留在
  未完成清单中。

## 18.3 2026-11-11 composite / VT / reference 增量（历史；当前权威见 §18.7）

本节是对 §18 的实现归属补充；不改写历史验证记录，也不把未执行的硬件门禁写成完成。

- **Identity 与 response 是一次 handoff**：`Surface Identity` pass 负责读取同代 headers、
  execution tables、lighting-surface map 和 params，写入每像素 identity tuple；composite 只
  消费已 admission 的 tuple 与 material payload。frame graph 将 response 逻辑资源 alias 到同一
  `surface_identity_buffer`，composite 读取 identity 后覆盖写 canonical 16-word response，避免
  Metal storage binding 上限和重复 allocation。identity admission 已实现，不等于完整 response
  family/channel/domain 组合已完成。
- **VT 的 owner 边界**：`MaterialVtProducer` 是 source filtering、demand/residency、atlas/page
  table upload 和 completion-gated publication 的 owner；`MaterialFrameSnapshotBundle` 将已发布
  material/execution/VT lease 固定为一代并由 frame graph 保活。Surface encode 负责 raster-time
  texture/VT sample，GI evaluator 负责次级命中材质消费，composite 绑定同代 texture rows 与
  VT page/config/atlas 重新 fold `SampledMaterial`；composite 不拥有 publication，也不能绕过
  generation/lease admission。bindless evaluator 的 direct texture heap/generation table 与
  non-bindless 的 VT/portable atlas 是两条已实现的资源路径，完整 semantic/lobe 组合仍开放。
- **P2-h reference 的正确表述**：OpenPBR reference closure、adapter field mapping、路径传输和
  固定多 bounce CPU golden 已实现；严格 GPU 没有可用 adapter 时只证明“未发生 dispatch/readback”，
  不证明 parity。实时 GPU ↔ reference image parity、真实材质/纹理组合、生产 integrator、跨
  backend/adapter 和 P50/P95/P99 仍是独立未闭合门禁。
- **无 TODO/占位的口径**：当前材质 runtime/authoring 生产路径没有以 `TODO`、`todo!`、
  `unimplemented!` 或静默 placeholder 分支充当实现。测试名和契约说明中的 “placeholder” 字样
  不应被解读为生产占位；仍未完成项必须按上面的 parity、覆盖范围和性能门禁表达。

## 18.4 2026-11-11 材质重构验证增量（历史；当前权威见 §18.7）

- texture semantic 已改为显式路由：surface-fold、dedicated-consumer、unsupported 三类分开；未知
  semantic 不再静默丢弃，CPU/WESL 均 fail-closed。`prism_render_shading` texture semantic 定向
  门禁为 **22 passed / 0 failed**。
- subsurface 的质量预算不再直接缩放已归一化的 wrapped-diffuse，修复白炉能量损失；Low/Medium/
  High/Ultra 白炉门禁已加入，subsurface 定向门禁为 **15 passed / 0 failed**。
- 当前回归：`prism_render_material` **892 passed**，authoring/MaterialX **67 passed**，
  `prism_render_app material::` **175 passed**，`composite_contract_tests` **19 passed**。
- 严格 Metal GPU 的 `physical_gpu_surface_encode_gbuffer_readback_and_composite_close_the_contract`
  已在真实物理 GPU 上通过（1 passed）；此前 identity 断言失败是验收测试在 composite 原位覆盖
  identity buffer 后才读取 prepass 的时序错误，已修正为 handoff 前读取。该结果只闭合
  Surface encode/GBuffer/identity/composite 纵向切片，不等于默认 Native 全帧、GI evaluator
  硬件 parity、实时↔reference 图像 parity 或性能门禁完成。

## 18.5 2026-11-12 当前执行增量

- `reference_pt_adapter` 现在从 canonical `GpuSurfaceParameters`、texture rows、sampled texels
  和动态通道构造独立 OpenPBR reference 输入；支持的 transmission/scatter、sheen、subsurface、
  thin-film、emission 等字段不再在 adapter 边界丢失。当前定向 adapter 测试为 **24 passed / 0 failed**，
  小图 CPU parity 的 RMSE 为 `2.1022634e-6`，最大绝对误差为 `1.9729137e-5`。
- Native registered response 现在要求已验证的 response source 才能发布 execution table；artifact-only
  SPIR-V 会在 GPU publication 前显式拒绝，避免把没有可链接实现的 registered program 与材质 rows
  混成一代。Native material 定向测试为 **177 passed / 0 failed**。
- 真实 Apple M2 RHI timestamp probe 已能完成 query/resolve/readback，并输出硬件 timestamp；同时已
  实现生产 Native 材质帧 sampler 和 raw-artifact admission，但当前仍没有真实生产 artifact。它仍未
  形成固定内容/adapter/backend 下可审定的 P50/P95/P99 和预算门禁，因此性能证据仍未完成。

## 18.6 2026-11-12 Native extraction/reconcile 增量

本轮把 Native 材质测试从 render-world 手动双写推进到生产 extraction/reconcile 路径：

- `RenderMaterials::new_with_builtin_execution()` 在生产 plugin 启动时安装 Lit/NPR/Unlit 的
  canonical builtin execution catalog；builtin catalog 只提供已验证的 dense plan/program/package
  身份，不生成 registered response source。
- `reconcile_native_materials` 在 `PrepareAssets` 从主世界材质快照同步 render-world
  `SceneRegistry` 与 `RenderMaterials`，处理 stable handle、revision update、generation replacement
  retirement，并仅对精确匹配的 builtin plan 自动安装 execution binding；registered plan 仍要求
  独立的 validated source/publication。
- queue fixture 已删除 render-world material row、execution table 和 binding 的手动写入。严格
  Apple M2/Metal Unlit HDR 门禁 **1/1 通过**，证明主世界材质可以走真实提取、同步、排队和
  identity/composite 纵向路径；builtin Lit response 门禁也已 **1/1 通过**，中心像素 GPU
  `0.18160228` 与 CPU `0.18169431` 的差值在 `0.002` 门限内。

当前仍未完成：

- registered/MaskBlend/channel/domain 的完整生产发布与消费、完整 texture/VT semantic 组合、GI
  evaluator 硬件 parity、默认主帧全帧 golden parity、realtime↔path-traced 图像 parity、跨
  backend/adapter 和 P50/P95/P99 性能证据仍未闭合。builtin Lit 的真实 Metal fixture 已在修正
  world-position/camera-view CPU oracle 后通过，但它只证明单个 canonical Lit 纵向切片。

## 18.7 2026-11-12 当前审计裁决（HEAD `45bc1af6ab`）

以下是当前应优先引用的状态；§18.1–§18.6 中带有旧日期、旧测试计数或旧 HEAD 的内容均保留为历史
增量，不再作为当前总裁决。

### 已完成的局部切片

- Native extraction/reconcile：生产 plugin 安装 canonical builtin execution catalog，并从主世界
  `ExtractedNativeMaterials` 同步到 render-world；Unlit 和 builtin Lit 均有真实 Apple M2/Metal
  纵向门禁，分别 **1/1** 通过。
- 原理化分层核心公式、OpenPBR path-traced reference 基础、受限 MaterialX/authoring 和
  `ReferencePtMaterialAdapter` 的字段映射/拒绝边界已实现；adapter 定向测试 **24/24** 通过。
- 生产材质性能 sampler、raw artifact parser/admission 已实现，能拒绝 summary-only、generic RHI
  probe 和伪造的 CPU timestamp；当前定向测试 **4 passed / 0 failed，2 ignored**，但 ignored
  生产采样/预算门仍缺真实 artifact，实现存在不等于已有性能证据。

### 部分完成

- Native composite、Material-VT/texture rows、GI evaluator 调度和 reference integrator 已形成
  生产接线或独立 CPU/局部 GPU 切片；它们尚未覆盖完整材质组合、默认主帧全帧或跨后端/适配器。
- registered response、MaskBlend、channel/domain、完整 texture semantic/VT 组合和 MaterialX
  编辑器闭环仍只有部分契约或受限路径。

### 仍未完成

- 默认 Native 主帧的 extraction → Surface encode → response/composite → HDR readback 与 CPU
  golden 全帧 parity。
- 完整 Lit/registered/MaskBlend/channel/domain/texture/VT/dynamic 组合，以及 GI evaluator 的
  真实硬件 dispatch/readback 和 CPU oracle parity。
- realtime GPU ↔ path-traced reference 图像级 parity、生产级完整 integrator 组合、跨
  backend/adapter 证据。
- 真实生产材质性能 artifact、固定内容/适配器/后端下的 P50/P95/P99 预算门禁。

因此，本节确认的是局部生产切片和证据边界，**不宣称材质重构整体完成**。

## 18.8 2026-11-12 当前 checkout 修正（HEAD `0e23ecae36`）

本节覆盖 §18.7 的旧 HEAD 和性能证据描述。前文历史增量保留不改写；本节才是当前
checkout 的材质状态裁决。

### 已新增的可验证证据

- `6c9dd243a3` 已把 registered response 的 validated source 接入生产 link seam，
  `0e23ecae36` 记录了该接线证据。它只证明已验证 source 才能进入 production execution
  table，不证明 registered response 的完整材质矩阵已经消费完成。
- `pkg/prism_render_app/tests/material_performance_evidence.rs` 的 production sampler 已
  使用主世界材质 extraction/reconcile、真实 Native draw、真实 GPU timestamp query 和
  runtime completion barrier；不再手工双写 render-world material row/work item。
- 当前真实 artifact 为 Apple M2 / Metal / `64x64` / `30` samples，commit 为
  `0e23ecae36e5d6225f07aea28e5d091e345a3fd7`，CPU P50/P95/P99 为
  `3,984,208/4,509,167/5,108,458 ns`，GPU P50/P95/P99 为
  `497,958/1,480,000/1,492,875 ns`，每样本 material upload 为 `196 bytes`。
- 上述 artifact 证明生产采样和逐样本统计链已运行；由于尚无 benchmark owner 审定的六个
  CPU/GPU 预算，P50/P95/P99 **预算 gate 仍未完成**。

### 当前未完成边界

- 默认 Native extraction → Surface encode → response/composite → HDR readback 的完整
  CPU golden 全帧 parity。
- 完整 registered/MaskBlend/channel/domain/texture/VT/dynamic 组合，以及 GI evaluator 的
  真实硬件 dispatch/readback 和 CPU oracle parity。
- realtime GPU ↔ path-traced reference 图像级 parity、完整生产 integrator 组合、跨
  backend/adapter parity。
- 完整 MaterialX vocabulary、任意图 shade-time 语义、编辑器闭环和性能预算 gate。

因此，`0e23ecae36` 之后的性能 artifact 和 registered link 证据只收窄了证据缺口，
不改变“材质重构整体未完成”的结论。

## 18.9 2026-11-12 Native 主世界材质 acceptance 增量

本轮继续收紧真实生产验收边界：`native_nonempty_lifecycle_acceptance` 不再在
render-world 手工写入 material row、execution table 或 execution binding，而是只在主世界
`PrismRenderScene` 发布材质记录、canonical builtin execution table 和 dynamic channel，再由
`ExtractedNativeMaterials` / `reconcile_native_materials` 进入 Native queue/composite。

- 严格命令 `PRISM_REQUIRE_GPU=1 cargo test -p prism_render_app --test
  native_nonempty_lifecycle_acceptance -- --nocapture` 在 Apple M2/Metal 上 **1 passed / 0 failed**。
- 该门禁同时证明 stable material handle、builtin execution publication、dynamic channel
  (`wetness = 0.5`) 和真实 Native mesh 的 extraction → reconcile → Surface/GBuffer/identity/
  composite 生命周期；不再把 render-world 手工双写当作主世界材质接线证据。
- 这只关闭了 builtin Unlit 的主世界材质生命周期切片。MaskBlend 的完整主世界 plan 发布、
  registered response、完整 dynamic/channel/domain/texture/VT 组合、默认主帧 CPU golden、
  GI 硬件 parity、realtime↔reference 图像 parity、跨 backend/adapter 和性能预算 gate 仍未完成。

因此，本增量提高了 Native 生产路径证据强度，但不改变“材质重构整体未完成”的结论。

## 18.10 2026-11-12 MaskBlend 消费切片增量

- `MaterialExecutionTables::builtin_with_mask_blends()` 已加入 canonical `Lit + NPR + wetness`
  dynamic-channel plan，并明确使用 `DirectOnly` domain；execution row、composition family 和
  channel mask 由 Rust 表与 GPU identity 合约共同校验。
- `prism_render_material` execution 定向测试当前为 **11 passed / 0 failed**，覆盖 builtin
  dense binding、MaskBlend domain/channel、execution row 和 sentinel 拒绝边界。
- Native acceptance fixture 已从主世界发布 MaskBlend、execution table、dynamic channel 和
  directional light，再经 extraction/reconcile 进入 composite；不再把 Lit/NPR 端点差异误判为
  program ID 映射问题。严格 `PRISM_REQUIRE_GPU=1 WGPU_BACKEND=metal` 门禁已在真实 Metal GPU
  上 **1 passed / 0 failed**，覆盖 HDR readback、16-word `ResponseOutput`、endpoint/midpoint
  插值、DirectOnly 非相关 lane 保持以及主世界 canonical lighting scene 消费。

本节确认 MaskBlend 的 execution 合约和一个真实 Metal 生产消费切片已闭合；registered 完整消费、完整
channel/domain/texture/VT 组合、默认主帧全帧 golden parity、GI 硬件 parity、realtime↔path-traced
图像 parity、跨 backend/adapter 和性能预算 gate 仍未完成。

## 18.11 2026-11-19 当前材质重构增量（HEAD `329f7fbd71`）

- 动态通道的 CPU/WESL quantization 和真实 Metal parity 已闭合；`dynamic_channels_match_on_device`
  为 **1 passed / 0 failed**，dissolve 边界门禁为 **4 passed / 0 failed**。
- registered response 已有独立真实 GPU dispatch/readback 对拍：两个已注册 permutation 与 CPU
  oracle 一致，未知 program、越界 permutation 和非零高位 permutation 均保持 quiet-NaN
  fail-closed；Apple M2/Metal 定向测试共 **4 passed / 0 failed**。
- 这两项是独立 response/动态契约门禁，不是默认 Native 全帧验收。原理化分层核心和
  path-traced reference 基础仍属于已实现的正确性基础；剩余工作是把所有组合接入默认生产主帧并
  完成 GPU↔reference 图像级对拍、GI 全组合、跨 backend/adapter 和性能预算门禁。

本节仍不改变“材质重构局部完成、整体未完成”的裁决。

## 18.12 2026-11-19 GI evaluator 参数纹理增量（HEAD `ca57c00477`）

- `native_gi_material_evaluator.wesl` 的参数纹理 semantic admission/消费契约已扩展到
  transmission、fuzz/sheen、subsurface、thin-film、thickness、base、specular、anisotropy、
  coat 和 emission-luminance；shader 端重新构造 `SampledMaterial` 时会消费对应字段，而不是
  只声明 semantic 常量。
- 新增 Native evaluator CPU oracle 覆盖，当前 OpenPBR 参数纹理和已有 texture semantic 两组
  定向测试为 **2 passed / 0 failed**。提交 `ca57c00477` 同时修复 evaluator 输出 buffer 的
  `COPY_SRC` usage、trace hit SSA 版本传递和 readback 记录长度，避免真实 GPU readback 因资源
  usage 或 resident capacity 读取而失败。
- 已记录的 Apple M2/Metal 独立 evaluator VT sample dispatch/readback 对拍为 **1/1**，并且
  trace → evaluator → candidate → GI → composite host graph 纵向门禁为 **1/1**；这些证据只
  证明 evaluator 独立切片和图依赖可执行，不证明默认 Native 主帧或完整 OpenPBR 材质矩阵。

当前仍未完成：GI evaluator 对完整 lobe/semantic/registered/MaskBlend/channel/domain/VT 组合的
硬件 readback 与 CPU oracle parity，默认 Native 全帧 CPU golden parity，realtime ↔ path-traced
图像级对拍，跨 backend/adapter，以及性能 P50/P95/P99 budget gate。因此本增量收窄了 evaluator
证据缺口，但不改变“材质重构局部完成、整体未完成”的总裁决。

## 18.13 2026-11-24 ParameterBlend authoring 与 GI evaluator 契约增量

- path-traced reference 的 authoring 侧已新增类型化 `OpticalParameterPayload`、
  `OpticalParameterSchema` 和 `SchemaAwareTerminalResolver`。`ParameterBlend` 现在先对同一
  schema 的 authored fields 做字段级 blend，再由 schema evaluator 生成 terminal response；
  response-only terminal、schema/content hash 不匹配和非法数值均 fail-closed，不会静默降级为
  response-space `Mix`。authoring 定向测试为 **10 passed / 0 failed**。
- Native GI evaluator shader 已补强 mask kind/domain、bindless/portable texture-row admission
  与 generation 校验，并成功通过 `cargo check --offline -p prism_render_app
  --test native_nonempty_lifecycle_acceptance --jobs 1`。这只是 Rust/WESL 编译及契约接线证据，
  不是 GI 完整矩阵的真实 GPU readback 证据。

本增量只关闭 authoring reference 对 `ParameterBlend` 的错误降级风险，并收紧 evaluator 的
fail-closed 边界；`ParameterBlend` 的生产静态 GPU ABI、GI 完整材质硬件 parity、默认 Native
全帧 CPU golden、realtime ↔ path-traced 图像 parity、第二 backend/adapter、完整
MaterialX/editor 业务调用和性能预算 gate 仍未完成。

## 18.14 2026-11-24 cross-backend acceptance fixture 修正

- 新增的 `cross_backend_adapter_acceptance` 现在使用一个真实有效的 builtin permutation
  count，并正确处理 wgpu buffer mapping 错误；离线 `--no-run` 编译通过，普通运行在无物理
  adapter 环境下明确输出 skip。
- 严格 `PRISM_REQUIRE_GPU=1` 运行会在没有物理 adapter 时失败，当前环境因此没有新增 GPU
  通过证据。该门禁覆盖 Metal/Vulkan/DX12 枚举和同一生产 unpacker/composite/GI evaluator
  dispatch，但只有实际 adapter 执行后才能计入跨 backend/adapter 完成。

本增量关闭 acceptance fixture 自身的错误拒绝和 mapping 编译缺口；跨 backend/adapter 实机
证据、完整材质矩阵和性能预算 gate 仍未完成。

## 18.15 2026-11-24 authoring ParameterBlend 到 Native acceptance 接线

- `SchemaAwareTerminalResolver` 已实现 runtime `OpticalTerminalResolver`，authoring artifact 的
  `ParameterBlend` 会沿 authored payload/schema 求值后生成 static optical response source；非线性
  quadratic schema 的 `0.5` 参数混合得到 reflectance `0.25`、transmittance `0.75`，不是
  response-space `0.5/0.5`。
- Native acceptance 已使用真实 `MaterialArtifact -> runtime response -> static source ->
  MaterialExecutionTables -> Native HDR readback` fixture；非 strict 定向测试 **1 passed / 0
  failed**，相关 Native integration `cargo check --offline` 通过。
- 严格 Metal 门禁在本机因没有 physical GPU adapter 失败，故本增量没有新增硬件 readback 或
  realtime↔reference parity 证据；这只关闭 authoring resolver 到 Native fixture 的接线缺口。

当前仍未完成：`ParameterBlend` 全材质矩阵和生产静态 GPU ABI、GI evaluator 完整材质 parity、
默认 Native 全帧 golden、realtime ↔ path-traced 图像级 parity、跨 backend/adapter、完整
MaterialX/editor 业务调用和 P50/P95/P99 性能预算 gate。

## 18.16 2026-11-24 reference adapter fail-closed 增量

- `ReferencePtMaterialAdapter` 现在使用 checked texture sampling；未知 texture semantic 在构造
  reference BSDF 前显式返回错误，不再经由兼容采样器静默生成失效材质。reference scene fixture
  同时固定为生产 OpenPBR adapter 路径，而不是历史 clearcoat-only 路径。
- `reference_pt_parity` 完整定向测试 **3 passed / 0 failed**：OpenPBR 场景 CPU parity、确定性
  和未知 semantic fail-closed 均通过；该证据仍是 CPU/reference oracle 证据。

这关闭了 reference adapter 的未知 semantic 静默降级缺口，但不关闭 realtime GPU ↔ path-traced
图像级 parity、真实材质/纹理/动态通道提取、生产多 bounce 场景矩阵、跨 backend/adapter 或性能
预算 gate。

后续工作树产物在物理 Metal 上通过 Native 纹理／区域遮罩的三档权重对拍；同时复跑了
Surface/GBuffer、单材质单反弹独立 reference、GI OpenPBR 与 VT，共 **5/5**；另重编复验了
共享 portable VT 采样 **1/1**。产物包含未入库的遮罩接线、VT 配置绑定和夹具；该结果不替代
干净提交复验、默认主帧完整材质矩阵、GI 遮罩矩阵或独立参考的真实资产多反弹验收。见核验文档 §8.18。

## 18.17 2026-11-24 Native 全 OpenPBR surface parity 门禁结果

- `native_nonempty_lifecycle_acceptance` 新增完整 `GpuSurfaceParameters` fixture，覆盖 base、emission、
  metallic/specular、transmission、coat、sheen、subsurface、anisotropy、thin-film 和 closure mask；
  CPU golden 使用与 Native composite shader 相同的最低合法 lobe budget，并比较 HDR 与 16-word
  `ResponseOutput` 的 direct、transmission、emission、coverage 通道。
- 早期复跑因无物理适配器未产生读回。后续以 `PRISM_REQUIRE_GPU=1 WGPU_BACKEND=metal`
  在物理设备上验收：默认首帧与恢复 **1/1**，非空主帧及生命周期 **6/6**。多瓣 OpenPBR
  用例独立计算覆盖与视向，逐像素比较 8×8 HDR 和 16-word `ResponseOutput`。

这关闭了所测多瓣组合的默认 Native 主帧 golden，不代表全材质矩阵。GI 完整矩阵、
realtime ↔ path-traced 图像 parity、跨 backend/adapter 和性能预算 gate 仍未完成。
材质重构仍是“局部完成、整体未完成”。

## 18.18 2026-11-24 Native texture/region mask 消费切片

- Native composite 的 mask consumer 已接入 material-local texture row 和 illumination-mask
  region semantic；texture/region 采样与 surface texture fold 共用 generation、VT/direct
  admission，vertex attribute 与 UV-channel 仍保持 fail-closed。SurfaceIdentity producer
  同步放行 region mask，避免 producer/consumer 合约不一致。
- 新增 physical GPU acceptance fixture：portable atlas 使用 1 texel 的真实非 bindless VT
  资源，依次执行 texture mask 与 region mask 的 identity → composite → HDR/16-word
  `ResponseOutput`，CPU Lit/NPR DirectOnly composition oracle 已接线。WESL build/link、Rust
  编译和 source/contract tests 均通过。
- 当前 checkout 无 physical adapter，定向 GPU 测试明确 **1 passed（skip）/0 failed**，没有新增
  GPU parity 证据；严格 GPU 门禁仍需在 Metal/Vulkan/DX12 等真实 adapter 上复跑。

本增量关闭了 texture/region mask 的 Native consumer 接线和 producer admission 缺口，但不关闭
GI evaluator 同矩阵硬件 readback、完整 vertex/UV mask producer、默认 Native 全帧 parity、
realtime ↔ path-traced 图像级 parity、跨 backend/adapter 或性能预算 gate。材质重构仍是
“局部完成、整体未完成”。

## 18.19 2026-11-24 ParameterBlend 旧 hook 删除

- 删除 authoring `TerminalResolver` 的 option-shaped `resolve_parameter_blend`/
  `resolve_parameter_blend_program` 默认入口，统一为带完整 `OpticalProgram` context 的
  `resolve_parameter_blend_program_checked`；没有 schema evaluator 的 resolver 只能显式
  `Ok(None)` fail-closed。
- 删除 runtime `OpticalTerminalResolver` 的旧小 hook 和默认参数混合实现，要求实现方直接提供
  `resolve_parameter_blend_program`；闭包 resolver 对 `ParameterBlend` 明确拒绝，只有
  `SchemaAwareTerminalResolver` 走 authored payload → schema evaluator → static source。
- authoring 全 targets、`prism_render_material` 全 targets 和 `prism_render_app --lib` 均通过；
  这次是 API 收敛和回归证据，不代表 ParameterBlend 已获得 GPU runtime node interpreter，当前
  设计仍是 publication-time 静态 codegen。

本增量关闭了未发布旧 API 和隐式兼容入口；ParameterBlend 的完整生产调用者、完整 MaterialX/editor
语义、GI evaluator 硬件矩阵、默认 Native 全帧 parity、realtime ↔ path-traced 图像 parity、
跨 backend/adapter 和性能预算 gate 仍未完成。

## 18.20 2026-11-24 Surface UV1 输入与 mask producer 边界复核

- Surface encode 现在在 direct、bin 和 queue-stage 三条 admission 入口统一安装 canonical UV1
  vertex input；作者提供 UV1 时保留其真实 offset，缺失时显式 alias UV0，重复或非 `Float32x2`
  的 UV1 直接拒绝。Surface shader 的 footprint、纹理 fold 和材质 GBuffer 使用同一 UV1 输入。
- Material-C 的当前 flags、malformed texture-row admission 和完整材质 GBuffer contract 已有
  source/unit 门禁；`cargo check --offline -p prism_render_app --lib --jobs 1` 通过，
  `forward_lit::tests` 为 **15 passed / 0 failed**。
- 这只关闭 canonical UV1 输入/alias 的 producer 缺口，不等于 UV-channel mask 已完成。execution
  ABI 目前仍把 `VertexAttr`/`UvChannel` 的 `mask_index` 固定为零，SurfaceData 没有独立 mask
  payload，SurfaceIdentity/Composite 因而继续对这两类 mask 显式 fail-closed。

在明确作者语义（vertex location、UV channel/component）以及对应 payload/attachment ABI 前，不能
凭固定 location 或复用 UV1 猜测 mask。当前仍未完成 GI evaluator 同矩阵硬件 parity、默认 Native
全帧 parity、realtime ↔ path-traced 图像 parity、跨 backend/adapter 和性能预算 gate。

## 18.26 2026-11-24 默认 Native fallback publication 修复

- `RenderMaterials::new_with_builtin_execution` 现在在安装 canonical builtin execution catalog 后，
  为永久 slot-zero fallback 完成一次显式 bootstrap publication，material epoch 从零进入有效的
  非零状态；普通测试用 `MaterialRegistry::new` 的未发布 `epoch == 0` 语义保持不变。
- 这修复了默认 Native offscreen 首帧的真实 admission 错误：此前 material/VT/执行表资源均已准备，
  但 fallback header 的 `material_epoch` 仍为零，被 composite generation proof 正确拒绝；修复后
  `native_app_update_drives_full_frame_and_fail_closed_recovery` 为 **1 passed / 0 failed**，首帧
  提交、12 个 graph pass 记录及 deferred completion/recovery 均通过。

该增量只关闭默认空场景首帧的 fallback publication/admission 缺口，不关闭非空完整材质矩阵、GI
evaluator 硬件 parity、realtime ↔ path-traced 图像 parity、跨 backend/adapter 或性能预算 gate。


## 18.27 2026-12-31 裁决更新（截至 L23）

§18.1–§18.26 的裁决停在 2026-11-24，此后 L0–L23 交付了分层光学拓扑、DAG 循环生成、薄膜干涉、
光谱模式、绝对介质栈桥接、法线方差与各向异性接口、双尺度 glint、状态图与按身份的参数绑定、
AAA 预设库、结构成本报告、不可信输入硬化与发布门禁。旧裁决因此**部分过期**，以本节为准：

**已交付（不再列为缺口）**：分层光学拓扑与循环式生成；三通道与光谱薄膜干涉（含作者参数、资产
字段与编辑器入口）；法线方差滤波与各向异性接口瓣；双尺度 glint（GPU 与 CPU 已对拍，见 §8.82）；
绝对介质栈到分层传输的双向桥接（仅吸收，散射拒绝）；状态图、状态绑定与编辑器时间轴；按稳定
`LayerIdentity` 定位的绑定；AAA 预设库；编译报告 v4 的分层结构成本与预算决策；1 MiB/128 层/深度
32 的不可信输入上限；发布门禁、发布产物与编辑器面板行。

**仍未完成（本节即当前裁决清单）**：

1. 默认 Native 主帧 extraction → Surface encode → response/composite → HDR 输出的 GPU readback 与
   CPU golden 全帧 parity；现有 Unlit/builtin Lit 与 layered 切片都不是全链证据。
2. 完整 Lit/registered/MaskBlend/channel/domain/texture/VT 组合消费，以及 GI evaluator 的真实硬件
   dispatch/readback 与 CPU oracle parity。
3. realtime GPU 与 path-traced reference 的图像级 parity、跨 backend（D3D12/Vulkan）与多适配器
   parity，以及固定内容/adapter/backend 下由 owner 审定的 P50/P95/P99 预算 gate。
4. 完整 MaterialX vocabulary、任意图 shade-time 语义与 MaterialX↔编辑器业务闭环。
5. 分层介质栈的散射（`sigma_s > 0`）、折射阴影、内部多次反射，以及与透明队列/GI 的边界语义。
6. 状态与损伤联动：损毁/剥落/切面、微位移/视差/露底层、网络同步与确定性重放的跨端验证；状态
   绑定进入运行时资产与发布产物。
7. 高级实时采样与时空重建：blue-noise/Sobol 按层预算、材质响应 history、reactive mask，以及
   噪声/闪烁/鬼影/层切换/VT miss 的门禁。
8. GPU 驱动的材质编译与调度：archetype/permutation 聚类、变体预热与异步编译、PSO/显存/每帧分派
   上限、闭包成本与首次显示成本报告、DDC。
9. 编辑器三视图（图/层/介质栈）与资产提交的自动报告流水线；预设的外部清单与版本迁移；发布的
   目录级原子性。
10. 光谱蓝端的有符号外推、光谱模式的运行期性能测量、光谱 glint 用例；细分纤维与绒面瓣。

**编号说明**：本节编号为 18.27，因为 §18.21–§18.25 在历史中从未写出（18.20 之后直接是 18.26）。
不伪造缺失章节的内容，只在此记账。

**结论**：材质重构在“分层光学拓扑、薄膜/光谱、状态绑定、预设、成本与不可信输入、发布门禁”这些
局部已达到可交付质量；"整体完成"的判断仍取决于上面 1–3 条证据缺口（主帧全链、GI 与跨后端、
realtime↔reference 图像与性能预算）。

## 18.28 2026-12-31 裁决更新（截至 L25）

§18.27 的结论仍成立，L24/L25 只关闭其中两条并把一条从“硬拒绝”改成“有边界的近似”：

| §18.27 条目 | L24/L25 后的状态 |
| --- | --- |
| 介质散射与折射阴影 | **部分关闭**：分层传输已有单次散射近似（能量守恒、角分布塌缩，§17.7.64），作者/桥接侧不再硬拒 `sigma_s > 0`；折射阴影、内部多次反射、GI 边界语义仍开放 |
| 三视图 / 预设外部清单 / 发布原子性 | **三视图与外部清单已关闭**（三视图 §17.7.65，版本化清单 `preset_manifest`/`check_preset_manifest` §17.7.70）；目录级原子发布仍开放 |
| 其余 8 条（主帧全链 readback golden、完整 registered/MaskBlend/channel/domain/VT + GI 硬件 parity、realtime↔PT 图像 parity、跨 backend/多适配器、P50/P95/P99 预算 gate、完整 MaterialX、状态损伤联动与进运行时资产、时空重建、GPU 编译调度/DDC、光谱蓝端与光谱 glint） | 不变，仍开放 |

两条新的能力边界必须写清楚，避免被当成完成：

1. 散射是**单次散射 + 方向塌缩**，不是随机游走。`tau` 大、反照率高时高估（`tau=5, a=0.8` 约 2.5×，
   §17.7.64.2），因此不能用于厚玻璃、蜡、皮肤这类多次散射主导的介质；它们仍属 §17.8.3 的独立能力档。
2. ~~三视图是**只读摘要**，不提供图编辑与介质栈编辑，也没有拓扑边清单与成本可视化。~~
   已部分由 L26 关闭：介质视图可编辑散射/吸收/厚度、图视图可选择与重排，见 `§17.7.67`；
   仍无插入/删除层、无拓扑边清单、无成本可视化。

结论不变：材质重构仍是“局部完成、整体未完成”；与之前相比，`prism_render_app` 已**没有已知的实测
失败用例**（glint 6% 由 `7d4394e7bb` 修掉，§8.82），剩余全部是证据缺口与能力档缺口。

## 18.29 2026-12-31 裁决更新（截至 L26）

L26 关闭了两条“工程化”条目的一部分，其余不变：

| §18.27/§18.28 条目 | L26 后的状态 |
| --- | --- |
| 8. GPU 编译调度与变体预热/DDC | **决策层已交付**：`schedule.rs` 给出变体键、优先级派发、每帧/in-flight 上限、合并与 LRU 缓存、12 项统计与两条固定种子随机测试（§17.7.66）；仍未接入 `execution`/`render_state` 消费方，也没有真实异步编译与 PSO/显存报告 |
| 9. 编辑器三视图与资产自动报告 | **视图编辑已关闭一半**：介质视图可步进散射/吸收/厚度、图视图可选层与重排（`LayerIdentity` 跟随），散射进入文档并可无损往返（§17.7.67）；插入/删除层由 L27/L28 补齐（邻层插入、复制层），资产提交报告见 §17.7.69；预设外部清单见 §17.7.70；发布仍非目录级原子 |
| 5. 介质散射与折射阴影 | 散射的**持久化缺口**已关闭（L25 只进了 IR/生成器，文档往返会丢，现由 `medium_scattering` input 修复）；折射阴影/内部多次反射/GI 边界仍开放，单次散射近似的能力边界不变（§17.7.64.2） |
| 各向异性散射 `g != 0` | **已关闭（delta 缩放近似档）**：`MediumScattering` 接受 `|g| <= 0.99`，只用 `sigma_s (1 - max(g, 0))` 烘焙，作者参数 `medium_anisotropy` 与 XML 持久化到位（§17.7.77）；`g < 0` 仍不缩放 |
| 其余（主帧全链 readback golden、完整 registered/MaskBlend/VT + GI 硬件 parity、realtime↔PT 图像 parity、跨 backend/多适配器、P50/P95/P99 预算 gate、完整 MaterialX、状态损伤联动、时空重建、光谱蓝端与光谱 glint、纤维/绒面） | 不变，仍开放 |

**结论**：L26 之后材质侧“缺失的机制”进一步收敛到两条硬骨头——**证据**（主帧全链、跨后端、图像级
parity、性能分位预算）与**物理能力档**（多次散射体积、损伤/时空、纤维与绒面）。两条都不适合再用
单点切片糊过去，需要单独的重型工作项。

## 18.30 2026-12-31 裁决更新（截至 L27）

L27 关闭了“纤维/绒面”这一物理能力档的第一条：

| §18.29 条目 | L27 后的状态 |
| --- | --- |
| 纤维/绒面（分层传输内） | **接口级绒面已交付**：`InterfaceSheen` 进 IR（单点准入、非恒等才进 hash）、CPU 复用引擎 Charlie 瓣、WGSL 四个纯函数 + 每接口一次 `layer_fibre` 加法、作者两个静态参数与编辑器行、40 组 naga 校验、绒面-free 逐位不变（§17.7.68）；仍无经/纬向纤维方向、无多次散射补偿、无 GPU 对拍、预设未使用 |
| 编辑器层编辑 | **邻层插入、复制层与资产报告已交付**：`insert-above`/`insert-below`、`copy`（全参数复制、新身份、一次 undo）、`material:report` 一行摘要、`material:presets` 列目录（§17.7.69/§17.7.70）；仍无“图视图删除层”与“跨文档复用层” |
| 反复出现的其余条目（主帧全链 readback golden、完整 registered/MaskBlend/VT + GI 硬件 parity、realtime↔PT 图像 parity、跨 backend/多适配器、P50/P95/P99 预算 gate、完整 MaterialX、状态损伤联动、时空重建、多次散射体积、折射阴影） | 不变，仍开放 |

**结论**：材质侧的“单点能力”已基本铺满（几何/薄膜/光谱/介质/状态/glint/各向异性/绒面/预设/调度/
发布门禁/三视图），剩下的开放项集中在**跨帧与跨设备的证据**和**体积多次散射**两类重型工作上；L27 之后
再往“加一个瓣”方向走，收益已经低于把证据链补齐。

## 18.31 2026-12-31 裁决更新（截至 L28）

| §18.30 条目 | L28 后的状态 |
| --- | --- |
| 预设外部清单与版本迁移 | **清单已关闭**：`preset_manifest`/`parse_preset_manifest`/`check_preset_manifest`/`preset_from_tag` + 版本化表头 + 十类拒绝用例，面板 `material:presets` 读同一份文本（§17.7.70）；迁移链与“外部清单覆盖内置目录”仍未做 |
| 图上/编辑器层编辑 | 复制层已交付（全参数、新身份、一次 undo）；图层删除与跨文档复用仍缺 |
| 其余（主帧全链 readback golden、跨后端/多适配器 P50-P95-P99、realtime↔PT 图像 parity、完整 MaterialX、状态损伤联动、时空重建、多次散射体积、折射阴影、目录级原子发布） | 不变，仍开放 |

**结论**：作者与流水线之间的接口已经闭合（清单可枚举、可对账、面板可见，层可插可复制可删除、提交有
一行报告），材质侧剩下的开放项全部落在**证据**与**物理能力档**上；L28 之后不应再加“编辑器动作”，
下一步应回到体积多次散射或主帧/跨后端证据。

## 18.33 2026-12-31 裁决更新（截至 L35）

| 事项 | 状态 |
| --- | --- |
| 薄膜的多次散射增益逐通道（§17.7.80） | **已关闭（光滑膜精确，粗糙膜近似）**。无膜栈字节不变，有膜栈 `+473…+557 B`；光谱模式仍用三通道求积上色 |
| 分层 CPU 求值成本（§17.7.79） | 已量化并加量级门禁（2/3/4 层 `195 µs / 2.5 ms / 21 ms` 每次采样） |
| 主帧全链 readback golden / 跨后端多适配器 P50-P95-P99 / realtime↔PT 图像 parity | 仍开放 |
| 介质不看 GI 与折射阴影、完整 MaterialX、GPU 编译调度接入消费方 | 仍开放 |
| 图视图与介质视图删除层（§17.7.81） | **已关闭**（栈至少留一层；undo 可恢复） |
| 介质视图重排（§17.7.81.4） | **已关闭**（与图视图共用同一编辑） |
| 目录级原子发布（§17.7.82） | **已关闭**（包目录一次 rename 换入） |
| release 成本复核、按权剪枝、一键置顶/置底、包内校验和 | 仍开放 |

## 18.32 2026-12-31 裁决更新（截至 L30）

| §18.31 条目 | L30 后的状态 |
| --- | --- |
| 多次散射体积 / 介质反射出口 | **已关闭（近似档）**：双通量 `(T, R)` 与反射瓣 `interface_medium_reflection_beam` 同时接入，CPU/WGSL 同表达式树，GPU 对拍 `max_rel = 4.79e-4`；半球求积表的 `attenuation` 一并改为双通量透射，两侧首次同源（§17.7.74）。逐通道反射率已补（§17.7.75）、`escape` 的内部回返已改为两束记账（§17.7.76）；仍未闭合：各向异性散射 `g != 0` 被拒、折射阴影与 GI 不看介质 |
| 发布清单能力档 | **已关闭**：清单新增 `film_spectrum` 与 `medium_model` 两个稳定 tag（§17.7.73） |
| 光谱采样的有符号权重（蓝端外推） | **已关闭**：四采样基改为拟合得到的非负凸组合 `[450, 470, 545, 600]`，薄膜集最差误差 `0.080684 → 0.062391`，`clamp` 降级为防御性；代价是两模式分离度变窄（§17.7.78） |
| 其余（主帧全链 readback golden、跨后端/多适配器 P50-P95-P99、realtime↔PT 图像 parity、完整 MaterialX、状态损伤联动、时空重建、GPU 编译调度接入消费方、目录级原子发布、图视图删除层） | 不变，仍开放 |

**结论**：介质这条线在本轮从“只有前向束的塌缩模型”变成“两个出口、两侧同源的近似档”，但它是**平面平行、各向同性、界面无耦合**的近似，不是体积路径追踪；下一步若要再往上走，代价最高的一项是把反射瓣升成三通道并让 `escape` 也分成两束（§17.7.74.5 前两条），收益最大的一项仍是证据链（主帧全链 readback golden 与跨后端/多适配器分位数）。

## 18.34 2026-12-31 裁决更新（截至 L37）

| 事项 | 状态 |
| --- | --- |
| 粗糙有膜界面的增益着色（§17.7.83） | **已关闭（宏观余弦比值近似）**。零厚度膜逐位不变，无膜与光滑膜栈字节不变；粗糙有膜栈 `+341…+349 B`，哈希更新 |
| 光滑膜的增益着色（§17.7.80） | 已关闭（Airy 精确） |
| 光谱模式下的粗糙膜着色 | 仍开放（求积表刻意用三通道，与四波长方向瓣不同源） |
| 主帧全链 readback golden / 跨后端多适配器 P50-P95-P99 / realtime↔PT 图像 parity | 仍开放 |
| 介质不进 GI 与折射阴影、完整 MaterialX、GPU 编译调度接入消费方 | 仍开放 |
| release 成本复核、按权剪枝、一键置顶/置底、包内校验和 | 仍开放 |

**结论**：薄膜这条线现在四个面上都同源（方向瓣、增益表、介质逃逸、光谱基），差别只在精度档：光滑界面精确、粗糙界面是宏观余弦比值、光谱模式是三通道求积。剩下的缺口集中在证据链，而不是材质模型本身。

## 18.35 2026-12-31 裁决更新（截至 L38）

| 事项 | 状态 |
| --- | --- |
| 三个不可信输入面的统一语料（§17.7.84） | **已关闭**：层栈/状态绑定/预设清单各 400–600 例固定种子变异，不 panic、接受即幂等、必有拒收；五个上限在边界两侧断言且校验守卫名 |
| 结构合法但语义矛盾的文档（跨对象引用、零厚度声明膜） | 仍开放（语料是字节级变异） |
| 编辑器侧 `publish.json` 读者 | 仍开放 |
| 覆盖率引导的模糊测试（cargo-fuzz） | 仍开放 |
| 主帧全链 readback golden / 跨后端多适配器分位数 / realtime↔PT 图像 parity | 仍开放（最高价值缺口） |

## 18.36 2026-12-31 裁决更新（截至 L40–L41）

| 事项 | 状态 |
| --- | --- |
| 发布包有读者（§17.7.86） | **已关闭**：`read_published_package` + `open_package` + `material:package:open`；版本先于字段、字节数对账、字段重名拒绝、哈希只信重编译 |
| 清单读取依赖排版（§17.7.86.4） | **已关闭**：改为结构化扫描，一行/多行等价，嵌套成员整体跳过不串味，错误带字节偏移 |
| 打开动作的按钮与目录选择器 | 仍开放（只有动作键） |
| 清单里 `layered_costs` 读回面板 | 仍开放（解析时整体跳过） |
| 主帧全链 readback golden / 跨后端多适配器分位数 / realtime↔PT 图像级 parity | 仍开放（最高价值缺口） |
| 介质不进 GI 与折射阴影、完整 MaterialX、按权剪枝、GPU 编译调度接入消费方 | 仍开放 |

本轮没有新增物理能力，只把“发布产物”这条链补齐到可读、可校验、可取证。至此材质链上“写得出、读得回、校验得住”的闭环是完整的；剩下的缺口集中在**证据**（GPU/跨后端/图像对拍）与**物理档位**（GI、体积、光谱细节）。
