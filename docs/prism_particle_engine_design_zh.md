# Prism Ember 粒子引擎设计与实现状态

> 面向 Prism 原生 ECS/App/RHI/RenderGraph 的数据导向、GPU-first、图编译式粒子/特效引擎。
> 借鉴 UE5 Niagara、Unity VFX Graph（HDRP）、Houdini POPs/DOPs、EmberGen、PopcornFX、Frostbite/Destiny GPU 粒子，取长补短。
> **着色一等公民**：粒子渲染复用共享材质系统的 closure/shading-model，PBR / NPR / 自定义 / 混合四者皆为一等公民，可达顶级次世代 AAA 质量。
> 本文档同时保留目标设计并记录代码落地状态。Ember 运行时和完整渲染依赖闭包都必须只使用 Prism 自有 ECS/App/RHI，禁止直接或传递依赖任何 `bevy_*` crate；仓库遗留 Bevy 场景/材质实现不得进入该闭包。采用经典数值仿真路线，不含 AI/ML 内容。

- 版本: v0.5（当前源码、定向验收证据与完整生产验收分别记录）
- 范围: 一步到位（含 Simulation Stages / 网格流体 / 光追碰撞受光 / 四等公民着色）
- 适用引擎: Prism 自有 ECS/App 与 Prism RHI/RenderGraph；不引入任何 `bevy_*` 依赖
- 关键依赖边界: `prism_ecs` / `prism_app`、`prism_render_driver`、`prism_render_graph`、Prism 材质/场景/着色 crate；GPU 后端通过 Prism RHI 提供
- 复用的现有设施: Prism RHI storage buffers、Prism RenderGraph、GPU-driven indirect submission、共享材质 closure/OIT、场景深度与运动矢量资源；具体以仓库现有 Prism crate API 为准
- 关联文档: `prism_material_pipeline_design_zh.md`（材质与着色一等公民契约）、`prism_aaa_advanced_features_zh.md`（PBR/NPR/混合高级特性分册）、`prism_physics_design_zh.md`（统一 XPBD/VBD 求解原语）

---

## 目录
1. 设计哲学与目标
2. 业界参考与采纳映射
3. 分层架构
4. 概念模型：System / Emitter / Stage / Renderer
5. 属性系统与 GPU 数据布局
6. 节点图与编译器：Graph → IR → WESL
7. Simulation Stages：通用迭代求解框架
8. Module / Force / DataInterface 插件体系
9. GPU 仿真管线（每帧全链路）
10. 高级仿真特性（XPBD/VBD、不可压缩流体、燃烧、涡量、群体）
11. 内存与缓冲池管理
12. 排序与透明：接入共享 OIT
13. 剔除与包围盒
14. 事件系统与数据通道
15. 渲染器矩阵
16. 粒子着色与材质集成：PBR/NPR/自定义/混合四等公民
17. PBR 粒子与体积着色
18. NPR 粒子与风格化着色
19. 混合与自定义着色
20. 体积光照与阴影（6-way / deep shadow / phase）
21. Motion Vector 与时序集成（TAA / 上采样）
22. 光追碰撞与受光（Solari）
23. GPU→CPU 反馈
24. CPU / GPU 双模拟
25. 数值积分与稳定性
26. 模拟空间与大世界
27. 属性压缩与带宽优化
28. 伸缩性与平台档案
29. 确定性与网络
30. 资产格式与作者工作流
31. Prism 集成层：API 与渲染图接线
32. 性能预算与效果验收
33. 质量与可信度基础设施
34. Crate 拆分与落地形态
35. 路线图与验收状态
36. 关键扩展点清单
37. 已确定的设计决策
38. 术语表
39. 验收基础设施与证据边界

---

## 1. 设计哲学与目标

对标商用旗舰特效引擎，确立六条铁律：

- **GPU-first, 零回读**：默认全流程 GPU（compute + indirect draw），百万级粒子不需要 CPU 逐帧回读。CPU 只提交少量 uniform 与 dispatch。
- **数据驱动 + ECS 原生**：Emitter 实例是 ECS 组件，System 是 Asset，完全融入 Prism 的 extract → prepare → queue 渲染管线。
- **图编译而非解释**：节点图在加载期编译成少量 WESL compute kernel，运行时零解释开销、可 specialize、可异步预热。这是相对 Niagara 运行时 VM 的关键差异化。
- **属性按需分配（Attribute-on-demand）**：图里没用到的属性不占显存，SoA 布局对齐带宽。
- **着色四等公民**：粒子不是"只会 additive 混合的贴片"。渲染阶段复用共享材质系统的 shading closure，**PBR / NPR / 自定义 / 混合**同为一等公民；风格化 VFX 与物理烟火在同一架构下皆可达 AAA 水准（§16-19）。
- **可扩展**：Module / Force / Renderer / DataInterface / Stage / ShadingModel 均为 trait 插件点，第三方可注册代码片段而无需改内核。

设计取舍总表：

| 维度 | Ember 选择 | 理由 |
|---|---|---|
| 执行位置 | GPU 默认 + CPU 可选回退 | 规模优先，兼容无 compute 平台 |
| 图执行 | 编译到 WESL kernel | 零解释、可 specialize、复用 pipeline_cache |
| 内存布局 | SoA + 按需分配 + 位宽量化 | 带宽是百万粒子瓶颈 |
| 分配策略 | free-list + 可选 compaction | 避免每帧全数组压缩 |
| 计数/派发 | GPU indirect dispatch/draw | 零回读、无 CPU 同步气泡 |
| 求解模型 | Spawn/Update + Simulation Stages + XPBD/VBD | 从粒子扩展到网格/邻域/约束求解器 |
| 着色模型 | 复用共享材质 closure（PBR/NPR/自定义/混合） | 四等公民、与主渲染一致、避免重写 |
| 透明 | 接入共享 OIT，不自建 | 与场景其他半透明统一排序/合成 |
| 时序 | 输出 motion vector | 与 TAA / 时序上采样正确耦合 |
| 图模型 | 先"堆叠"后"任意 DAG" | 易用先行，灵活演进 |
| 碰撞 | depth/SDF/光追 三档 | 精度与硬件兼容分级 |
| 确定性 | hash RNG + 固定 dt 可选 | 回放/网络同步 |

---

## 2. 业界参考与采纳映射

| 来源引擎 | 关键机制 | Ember 采纳映射 |
|---|---|---|
| UE **Niagara** | Emitter/System、Module 堆叠、Simulation Stages、Data Interfaces、Data Channels、Scalability、Lightweight Emitters | §4/§7/§8/§14/§28 |
| Unity **VFX Graph (HDRP)** | Context/Block、图→HLSL 代码生成、GPU Events、Strips、Attribute Map/Point Cache、Sample Mesh/SDF/Texture、**六向光照贴图烟雾、Shader Graph 输出（PBR/自定义 lit）** | §6/§14/§8/§16/§17/§20/§30 |
| Houdini **POPs/DOPs** | 属性中心、microsolver 组合、VEX wrangle、VDB/SDF 碰撞、Groups、Pyro（燃烧/涡量） | §7/§8/§5/§10 |
| **EmberGen** | 实时 GPU 体素流体（烟/火/爆炸）、涡量约束、六向光照导出 | §10/§20 |
| **PopcornFX** | Evolver、平台档案、CPU+GPU 混合、属性采样器 | §28/§24 |
| Frostbite / Destiny GPU 粒子 | persistent-thread、GPU 排序、indirect、tile 化、**体积雾/粒子光照注入** | §9/§12/§20 |
| Guerrilla（Decima）体积 | 六向光照 rig、体积自阴影、phase function | §20 |
| GPU Gems / 实时体积 | curl-noise、软粒子、深度碰撞、vector field、deep shadow maps | §8/§20 |
| **风格化标杆**（原神 / 崩坏3 / 明日方舟 / Guilty Gear Xrd / Arc System Works） | 渐变色阶、描边、程序化 SDF 形状、速度线、能量环、天使环高光 | §18 |
| UE **Lumen / VSM / Nanite / TSR** | 粒子接入 GI / 虚拟阴影 / 时序上采样的共享基底服务 | §17/§20/§21/§22 |

**次世代差异化**（相对 Niagara/VFX Graph 的组合优势）：
- 通过 Prism 的光线查询/场景可见性接口实现可选的**粒子碰撞与受光/软阴影**（§22）；粒子系统不绑定特定 GI/RT 实现。
- 用 `occlusion_culling` HZB 做**粒子遮挡剔除**（§13）。
- 用 `gpu_readback` 做**GPU→gameplay 事件反馈**（§23）。
- **粒子着色复用共享材质 closure**，PBR/NPR/自定义/混合四等公民（§16），且天然继承基底高级服务：聚类+RT 光照、虚拟阴影、体积 GI、时序上采样——这是把 VFX 从"贴片时代"抬到"次世代 AAA"的关键。

---

## 3. 分层架构

```
Layer 7  作者层 Authoring   图编辑器 / 模板继承 / 热重载 / 点缓存导入 / 材质预览
Layer 6  着色层 Shading     ShadingModel（PBR/NPR/自定义/混合）→ 共享材质 closure / OIT
Layer 5  编译层 Compiler     节点图 → IR → 优化 → WESL codegen + 资源布局
Layer 4  ECS 集成层          EmberSystem Asset + Instance Component + Prism App Plugin
Layer 3  仿真调度层          Prism ECS extraction → prepare → RenderGraph simulation → queue
Layer 2  GPU 执行层          缓冲池 / free-list / compute passes / indirect / 排序 / 剔除
Layer 1  渲染层 Renderers    Sprite / Mesh / Ribbon / Light / Decal / Volume
```

逻辑 crate 拆分目标（实际可按仓库边界合并，不要求逐项创建同名 crate）：

| Crate | 职责 |
|---|---|
| `prism_particle` | 用户 API、Asset、Instance Component、Module/Force/DataInterface/ShadingModel、CPU reference |
| `prism_particle_graph` | 图 → IR → Prism shader codegen、属性活跃性分析、着色特化 key |
| `prism_particle_render` | Prism ECS extract/prepare/queue、RenderGraph 节点、GPU 缓冲、indirect draw、OIT/motion vector 接线 |
| `prism_particle_tools`（可选） | 图编辑器与预览 |

**边界声明（避免重复造轮子）**：Ember 只负责"生几何 + 跑仿真 + 提交实例"。**着色走共享材质 closure、透明走共享 OIT、光照/阴影/GI/上采样走共享基底服务**（见 §16 与关联文档）。Ember 不重写 BRDF、不重写 OIT、不重写虚拟阴影，只作为这些服务的消费者与实例提供者。

---

## 4. 概念模型：System / Emitter / Stage / Renderer

三层结构，语义收紧自 Niagara：

```
EmberSystem  (资产: 一整个特效, 如"爆炸")
 └─ Emitter[]  (一类粒子: 火焰芯 / 火星 / 烟)
     ├─ Attributes 布局 (position, velocity, color, age, ...)
     ├─ Stages[] (有序执行阶段, 见 §7)
     ├─ Events / Data Channels (见 §14)
     ├─ ShadingModel (PBR/NPR/自定义/混合, 见 §16)
     └─ Renderers[] (一个 emitter 可挂多个渲染器)
```

一个 System 内**不同 Emitter 可用不同 ShadingModel**（火焰 PBR + 卡通烟 NPR），这正是"混合引擎"在特效层的体现（§19）。

**Stage 频率语义**：

| Stage 类别 | 频率 | 典型用途 |
|---|---|---|
| EmitterSpawn | 系统生成 1 次 | 初始化 emitter 级参数 |
| EmitterUpdate | 每帧 1 次（单线程） | 计算本帧 spawn 数、发射器动画、写 indirect args |
| ParticleSpawn | 每新粒子 1 次 | 初始位置/速度/生命/颜色 |
| ParticleUpdate | 每存活粒子每帧 1 次 | 力/积分/碰撞/曲线/事件 |
| SimulationStage | 见 §7 | 网格流体 / 邻域 / 约束迭代 / 事件消费 |

---

## 5. 属性系统与 GPU 数据布局

### 5.1 属性系统
- 属性 = `(name, type, semantic)`。内置语义：Position / Velocity / Age / Lifetime / Color / Size / Rotation / Scale / Alive / ParticleId / RibbonId / SortKey / **Normal / Tangent / Emissive / Roughness / Metallic / MaterialId / ShadingParams**，也支持自定义属性。
- **SoA 布局**：每个属性一段 storage buffer，`buf[particle_index]`，带宽友好。
- **按需分配**：编译器分析图，仅为被读写的属性分配缓冲；未使用语义零占用。着色需要的属性（法线/粗糙度等）仅在对应 ShadingModel 启用时分配。
- **原地 vs ping-pong**：默认原地更新；仅"读旧写新"的属性做双缓冲，由编译器自动决定，最小化显存。

### 5.2 粒子池布局（per Emitter, GPU）
```
ParticlePool
├─ attribute buffers   : SoA, 容量 = capacity（编译期上限）
├─ alive_list  (u32[])  : 存活索引，紧凑
├─ free_list   (u32 栈) : 空闲槽栈
├─ counters (atomic)    : alive_count / spawn_count / dead_count
├─ indirect_dispatch    : workgroup 数（由 alive_count 推导）
├─ indirect_draw        : 实例数（渲染 pass 填）
├─ prev_transform       : 上帧位置/矩阵（motion vector, §21）
└─ bounds (AABB)        : GPU reduction 或固定 bounds
```

### 5.3 CPU 侧组件
```
EmberSystem(Handle<EmberSystemAsset>)   // 引用编译后的系统
EmberSystemInstance {
    transform, playback(time/rate/loop/seed),
    emitter_states[], user_params(exposed 参数),
    sim_space(Local/World/Hybrid), bounds_mode,
    lod_bias, budget_override, quality_override,
    shading_override,   // 运行期切 PBR/NPR/混合档
}
```

---

## 6. 节点图与编译器：Graph → IR → WESL

### 6.1 为什么编译
Niagara 运行时 VM 有解释开销；VFX Graph 走"图 → HLSL codegen"。Ember 走 **图 → IR → WESL kernel**，配合 Prism 现有 `pipeline_cache` + `pipeline_specializer` + naga_oil，做到零解释、可特化、异步预热。着色 kernel 同样由图/材质编译产出（§16）。

### 6.2 编译流水线
```
Graph(.ember)
  → 语义校验     (类型 / 属性读写 / 环路检测 / ShadingModel 兼容)
  → IR (SSA-like, 属性读写标注)
  → 优化         (常量折叠 / 死代码消除 / 属性活跃性 → 缓冲裁剪 / ping-pong 决策)
  → codegen      (每个 Stage 生成一个 WESL compute entry, 内联所有 Module;
                   每个 Renderer×ShadingModel 生成 draw kernel, 内联 closure)
  → 特化 key      (属性布局 / 宏开关 / 着色模型 / 平台档), 交给 pipeline_cache
```
产物：`spawn.wesl` / `update.wesl` / 各 Stage kernel / 各 Renderer draw kernel（含 shading closure）/ 缓冲布局 / bind group layout / indirect 参数 kernel。

### 6.3 表达式与绑定
- **表达式语言**：仿 VEX/HLSL 的小型表达式（`@position += @velocity * dt`），编译进 kernel。
- **曲线/渐变**：Curve/Gradient 烘焙成 1D 纹理或 SSBO LUT，kernel 采样避免分支。NPR 色阶 ramp 亦复用此机制（§18）。
- **Property Binder / Data Interface**：CPU 把场景数据（相机/光/时间/音频/骨骼/SDF）写入 uniform/storage，供图只读采样（见 §8）。

---

## 7. Simulation Stages：通用迭代求解框架

只有 spawn/update 不足以做流体、邻域、绳索。引入 Niagara Simulation Stages + Houdini microsolver 的通用迭代模型。每个 Stage 声明**迭代域(Iteration Domain)**：

| 迭代域 | dispatch 依据 | 用途 |
|---|---|---|
| `PerParticle` | alive_count（indirect） | 常规力/积分/生命 |
| `PerNeighborCell` | 空间哈希网格单元数 | 建网格 / 邻域查询（flocking、SPH-lite、碰撞对） |
| `PerGridVoxel` | 3D 网格分辨率 | 体素流体（烟/火）：平流、扩散、压力投影 |
| `PerConstraint` | 约束批次数 | XPBD/VBD 约束迭代（绳索/布片/软体，见 §10） |
| `PerEvent` | 事件缓冲计数 | 从事件生成粒子 |
| `Custom(count)` | 用户指定 | 通用 compute |

- **迭代次数**：Stage 可设 `iterations = N`（如流体 Jacobi 压力投影多次、XPBD 约束多次），编译器展开成多次 dispatch。
- **网格属性**：属性除 per-particle SoA 外，可声明为 **grid attribute（3D 纹理/SSBO）**，Stage 间 ping-pong。烟火 = 粒子采样速度场 + 速度场自身用网格 Stage 求解。
- **邻域网格**：build（散列插入）→ query（遍历 27 邻域），供碰撞对/群体/SPH。
- **读写作用域**：每 Stage 声明读/写集（粒子/网格/全局），编译器据此插入最少 barrier 与 ping-pong。

这样火花(per-particle)、烟(网格流体)、群体(邻域)、绳索/布(约束迭代)统一在一个框架里。

---

## 8. Module / Force / DataInterface 插件体系

### 8.1 统一插件 trait
```
trait EmberModule {
    fn stage(&self) -> StageKind;
    fn required_attributes(&self) -> &[AttrSemantic];  // 用于按需分配
    fn resources(&self) -> &[ResourceDecl];            // uniform/curve/texture
    fn emit_wesl(&self, ctx: &mut CodegenCtx);         // 生成内联代码
}
trait DataInterface {
    fn bindings(&self) -> &[ResourceDecl];
    fn emit_wesl_functions(&self, ctx: &mut CodegenCtx); // 生成 sample_* 函数
}
```

### 8.2 内置 Module 库（首发）
- **生成**：Rate / Burst / Distribution（点/球/盒/圆锥/网格表面/骨骼/SDF 表面采样）
- **初始化**：Set Position/Velocity/Color/Size/Life/Rotation、Random Range、Inherit Velocity
- **力**：Gravity、Drag、Vortex、Point/Line Attractor、Curl Noise、Wind、Vector Field(3D 纹理)
- **碰撞**：Plane、Depth-buffer、SDF、（可选）光追（§22）、反弹/摩擦
- **约束**：Distance/Bend/Volume（XPBD 原语，对接 §10 与 physics_core）
- **生命周期**：Age/Kill、Color/Size/Velocity-over-life（曲线 LUT）
- **事件**：Emit on Death/Collision/Spawn/Condition → 触发其他 emitter（§14）

### 8.3 DataInterface / 采样器清单
- **几何**：Sample Mesh（表面/顶点/三角形重心插值）、Skeletal Mesh（蒙皮位置/速度）、Spline/Curve
- **场**：Texture2D/3D（vector field / 密度）、SDF/VDB（碰撞与吸附，法线=梯度）、Point Cache（烘焙点云）
- **场景**：Prism Camera、Depth/Normal（碰撞/软粒子）、聚类灯光、光线查询场景、GI Probe / Irradiance（受光，§17）
- **信号**：Audio 频谱、Curve/Gradient LUT、Global（time/dt/frame/随机流）
- **交互**：UserParam（Property Binder）、自建 Grid/Neighbor 结构

---

## 9. GPU 仿真管线（每帧全链路）

渲染图中新增一条 compute 子图，置于主渲染之前。每个 Emitter 一帧：

```
1. EmitterUpdate     1 线程/emitter：算 spawn_count，写 indirect args
2. Spawn/Emit        dispatch spawn_count：从 free_list 取槽，跑 ParticleSpawn kernel
3. SimulationStages  按 §7 顺序执行（含 ParticleUpdate、网格、邻域、约束、事件消费）
4. Event Scatter     写事件 ring buffer / Data Channel（§14）
5. Compaction(可选)  prefix-sum 重建 alive_list（碎片率高时）
6. Bounds            GPU reduction 求 AABB（或固定 bounds）
7. Cull              视锥 / 距离 / HZB 遮挡（§13），填可见实例
8. Sort(条件)        半透明按视深排序（§12）
9. Fill Draw Args    写 indirect_draw 实例数与实例缓冲（含 prev_transform for MV）
10. Render Draw       indirect draw，运行选定 ShadingModel closure（§14-19）
```

**关键性能技术**
- **Indirect dispatch/draw**：workgroup 数与实例数全 GPU 侧算，CPU 不知道粒子数，零回读、零同步气泡（复用 `gpu_preprocessing`/`meshlet` 经验）。
- **Async compute**：仿真与上一帧后处理/阴影 overlap（后端支持独立 compute 队列时）。
- **Persistent-thread（可选）**：固定 workgroup 数 + grid-stride 循环，减少 dispatch 数与 tail 效应。
- **Barrier 最小化**：编译器按 Stage 读写集合并同类 Stage、插最少屏障。

---

## 10. 高级仿真特性（XPBD/VBD、不可压缩流体、燃烧、涡量、群体）

对标 Houdini Pyro / EmberGen / Niagara，补齐"看起来次世代"的仿真质感。**约束求解原语对齐 `prism_physics_core` 的统一 XPBD/VBD**，粒子系统只产几何/约束数据、不重写求解器。

- **XPBD / VBD 约束**：距离/弯曲/体积/各向异性约束，供绳索、飘带布片、软体碎片、可撕裂网格。子步 compliance、`PerConstraint` 迭代域批处理（图着色避免写冲突）。VBD 作为高稳定档插槽。
- **不可压缩流体**：`PerGridVoxel` 平流（semi-Lagrangian / MacCormack 去数值耗散）→ 扩散 → **压力投影**（Jacobi 近似档 / multigrid 精确档）→ 速度回写。粒子从速度场平流形成烟火。开放问题 §37 给出近似先行、精确演进的路线。
- **燃烧模型（combustion）**：温度/燃料/烟三通道耦合，温度驱动浮力与 blackbody 自发光（§17），燃料消耗生成烟与热浪扭曲。
- **涡量约束（vorticity confinement）**：向速度场注入涡量补偿数值耗散，保住烟的卷曲细节——次世代烟火的关键质感来源。
- **群体 / Boids**：邻域网格支撑分离/对齐/聚合三规则 + 目标追踪，做鸟群/鱼群/萤火。
- **大规模碎裂**：碎块粒子挂 mesh 渲染器 + XPBD 刚体近似 + 光追/SDF 碰撞，做爆炸崩塌。
- **两向耦合（可选高档）**：流体/布/碎块对角色施加反作用力，经 §23 少量回读或 GPU 侧共享缓冲对接 physics_core。

---

## 11. 内存与缓冲池管理

- **BufferPool**：按容量分档复用 storage buffer，减少分配抖动；系统销毁归还。
- **Free-list 分配**：spawn kernel 从 dead 栈弹槽；update kernel 将死亡粒子压回。避免每帧全数组压缩。
- **Compaction**：碎片率超阈值时做一次 stream-compaction（prefix-sum）重建 alive_list，保证渲染实例连续。
- **容量策略**：每 emitter 固定 capacity 上限；超发丢弃或复用最老粒子（作者可选）。
- **显存预算闭环**：与 §28/§32 预算对接，超预算触发降级。

---

## 12. 排序与透明：接入共享 OIT

**Ember 不自建 OIT**，接入场景共享的透明合成路径，使粒子与其他半透明物体正确互相排序/合成。

| 混合模式 | 是否需排序 | 方案 |
|---|---|---|
| Additive / Premultiplied | 否 | 顺序无关，最省，直接 additive phase |
| Alpha blend 半透明 | 是 | 优先接入共享 OIT（MBOIT / WBOIT / per-pixel linked list）；无 OIT 时回退视深 key 的 one-sweep radix（大量）/ bitonic（少量） |
| Alpha mask / Opaque | 否 | 深度测试，无需排序 |

- **与场景统一**：走共享 OIT 时，粒子与半透明网格、毛发、布料在同一合成中按深度加权，避免"粒子永远盖在物体前/后"的经典穿插错误。
- **优化**：仅排序**可见（剔除后）**粒子；远距离 LOD 关闭排序；排序 key 量化到 16-bit 降带宽；per-tile/per-slice 局部排序。
- **深度感知**：软粒子/体积走共享 depth prepass 做深度淡出，避免硬边穿插。

---

## 13. 剔除与包围盒

- **包围盒**：GPU reduction 求 alive AABB，或固定 bounds（省算力，作者可选）。
- **多级剔除**：视锥 → 距离/屏占比 → **HZB 遮挡剔除**（复用 `occlusion_culling`，被遮挡的 emitter/tile 不渲染甚至不模拟）。
- **显著性睡眠**：屏占比过小自动睡眠，重新可见唤醒（保留/重置由作者定）。
- 剔除结果决定 indirect draw 实例数与是否跳过排序/仿真。

---

## 14. 事件系统与数据通道

两级事件体系：

- **GPU Event（emitter 内，同帧轻量）**：类型 OnSpawn/OnDeath/OnCollision/OnCondition。写 per-emitter append buffer（原子），下一 `PerEvent` Stage 消费并 spawn，继承发起者属性。
- **Data Channel（跨 system，可跨帧，命名）**：append/consume 环形缓冲。System A 写（如"每个爆炸点"），System B/C 读并 spawn（火星/冲击波/烟）。
  - 背压：溢出丢弃并计数上报。
  - 跨帧：可保留 1 帧延迟以打断依赖环、便于并行。

---

## 15. 渲染器矩阵

本节列出目标能力；当前 surface renderer、作者接口和软深度的实际边界见 §34.1，不能把下表的共享着色、场景消费者或 motion vector 视为已交付。

一个 emitter 可挂多个渲染器，均走 indirect draw，接入 `render_phase`（Transparent3d / AlphaMask3d / Opaque3d）。**每个渲染器都可搭配任意 ShadingModel（PBR/NPR/自定义/混合，§16）**。

| 渲染器 | 说明 | 支持的着色 |
|---|---|---|
| Sprite/Billboard | 相机对齐/速度对齐/固定轴；flipbook；软粒子；SDF 形状（NPR 锐利形状） | PBR-lit / NPR / additive / 自定义 |
| Mesh | 每粒子一网格实例，复用实例化 + gpu_preprocessing | 全 closure（含各向异性/清漆） |
| Ribbon/Trail | 按 RibbonId 串链，GPU 生成条带几何 | PBR-lit / NPR 速度线 / additive |
| Beam | 两点/多点链，闪电/激光 | NPR 能量 / additive |
| Light | 粒子驱动点光/体积光，对接 Prism clustered-light 服务，数量受限 + LOD | — |
| Decal | 落地贴花，接入 deferred/forward decal | PBR / NPR |
| Volume | 网格流体密度场光线步进（对接 §10 与 §20） | 体积 PBR / 风格化体积 |

**Ribbon GPU 生成**：

1. 构建 pass：按 emitter/RibbonId 分组，以不可变 u64 birth sequence 排序，不能用 age、池槽号或 scatter 顺序代替出生身份；独立 head/count 与邻居缓冲属于目标扩展。
2. 几何 pass：每段生成四边形条带，宽度=SizeOverLife，法线朝相机或速度，UV 沿弧长参数化，切线供各向异性着色。
3. 断裂检测（相邻年龄差超阈值断开）、tessellation LOD。

- 排序结果 → 实例缓冲直接被 indirect draw 消费。
- 软粒子/体积复用 core_pipeline 的 depth prepass；所有渲染器可写 motion vector（§21）。

---

## 16. 粒子着色与材质集成：PBR/NPR/自定义/混合四等公民

本节描述共享材质集成目标。当前已有 `shading_closure_codegen.rs` 生成 closure 调用和按需 binding，不只是描述合同；但固定 surface renderer 仍使用窄材质，尚未完成这些 closure 与共享场景光照的生产接线，详见 §34.1、§35。

**核心立场**：粒子渲染阶段调用共享材质系统的 shading closure，与主渲染完全一致。ShadingModel 是 emitter（或单粒子）级选项，四者皆为一等公民：

```
enum EmberShadingModel {
    Unlit,          // 传统 additive/自发光（最省，能量特效常用）
    Pbr,            // 物理光照，走共享 PBR closure（§17）
    Npr,            // 风格化，走共享 NPR closure（§18）
    Custom(handle), // 用户 WESL closure，走材质扩展点（§19）
    Hybrid { base, overlay, weight },  // 混合（§19）
}
```

- **编译期特化**：`Renderer × ShadingModel` 生成对应 draw kernel，内联所选 closure；未用属性不分配（如 Unlit 不占 Normal/Roughness）。
- **继承基底高级服务**：无论 PBR 还是 NPR，粒子都能消费共享基底服务——聚类光照 + RT 光照、虚拟阴影（VSM）接收与投射、体积/屏幕空间 GI、时序上采样（§21）、光追反射与受光（§22）。**这些是着色轴之上的共享服务，NPR 同样享有**（差异只在"如何响应光照"，见关联的 AAA 高级特性分册）。
- **材质契约对齐**：属性里的 MaterialId/ShadingParams 映射到共享材质参数，粒子与场景材质走同一 bind group 组织思路，避免两套体系。

四等公民与"混合引擎"关系：一个 System 内多 Emitter 各选 ShadingModel，即在特效层实现 PBR/NPR/混合共存；单粒子级混合权重实现更细粒度过渡（§19）。

---

## 17. PBR 粒子与体积着色

面向物理真实的烟、火、火星、碎屑、水花。

- **受光贴片/网格粒子**：Sprite 用 billboard 法线或法线贴图，Mesh 用真实法线；走共享 PBR closure（GGX + 多散近似），接入 Prism 聚类光照、阴影贴图/VSM、GI probe/irradiance 与可选 RT 可见性服务。
- **体积烟雾 PBR**：
  - **单次 + 多次散射**：单散射逐光源采样透过率，多散射用近似（如 blur/ambient 项或 Guerrilla 风格能量补偿），避免烟"发死黑"。
  - **相位函数**：Henyey-Greenstein（各向异性 g），或 double-lobe（前向+后向）表现真实烟的边缘辉光。
  - **自阴影**：deep shadow / deep opacity maps（§20），烟内部正确变暗。
  - **六向光照 rig**：预积分六方向进出光照，运行期按光向插值（VFX Graph / Guerrilla 方案），廉价近似体积散射。
- **火焰 blackbody**：温度（§10 燃烧通道）→ 普朗克黑体谱 → emissive 颜色/强度，物理正确的红→黄→白热渐变，接 HDR/bloom。
- **折射 / 热浪扭曲**：粒子写屏幕空间偏移（法线/密度驱动），采样场景颜色实现折射与热浪，走共享折射路径。
- **参与介质耦合**：粒子体积可注入场景体积雾/大气，接收方向光体积阴影。

效果目标：物理烟火在直射/背光/环境光下响应正确，边缘有散射辉光，内部有自阴影层次，与场景光照/GI/雾统一。

---

## 18. NPR 粒子与风格化着色

对标原神 / 崩坏3 / 明日方舟 / Guilty Gear Xrd 等顶级风格化标杆。**NPR 是完整一等公民**，享有几何、剔除、排序、时序、体积、阴影全部基底能力，仅"光照响应"风格化。

- **渐变色阶 / Ramp**：按受光量或年龄/速度采样 1D ramp（§6.2 LUT），得色阶量化的卡通明暗；支持双 ramp（受光/背光）。
- **描边（Outline）**：
  - Sprite：SDF 距离场生成锐利轮廓与描边（比 alpha-test 边缘更干净），或屏幕空间边缘检测。
  - Mesh 粒子：背面外扩描边 / 法线-深度边缘检测。
- **程序化 SDF 形状**：用 SDF 定义星芒、环、多边形能量形状，分辨率无关、边缘锐利——风格化能量特效的核心。
- **速度线 / 冲击波环**：Ribbon/Beam + NPR ramp 表现打击感速度线、扩散冲击环、能量波纹（UV 流动 + 菲涅尔边缘增强）。
- **天使环 / 形状化高光**：把高光响应重塑为艺术可控形状（对偶 §17 的物理高光），用于魔法/能量粒子。
- **卡通体积**：风格化烟走离散阴影带 + 描边轮廓的"cel volumetric"，而非物理散射，保持手绘感。
- **法线卡通化 / 平滑法线**：Mesh 粒子用平滑或自定义法线避免碎面，配合色阶得干净卡通面。
- **光照响应可调**：NPR closure 仍读取共享光照/阴影/GI 数据，但以风格化传递函数映射（阈值化、量化、ramp 重映射），因此虚拟阴影、体积 GI、RT 受光对 NPR 一样生效，只是"呈现"不同。

效果目标：风格化 VFX 达到主机级二次元/卡通渲染质感，轮廓干净、色阶分明、能量形状锐利，且能吃到场景阴影与光照信息。

---

## 19. 混合与自定义着色

- **Emitter 级混合**：同 System 内火焰用 Pbr、烟用 Npr、能量核用 Unlit——天然"混合引擎"。
- **单粒子级混合**：`Hybrid { base, overlay, weight }`，先算 base（如 PBR 受光）再叠 overlay（如 NPR rim/gradient），weight 可由属性（年龄/速度/受光）驱动，实现"物理受光 + 风格化描边/辉光"的过渡效果，或从写实烟渐变为风格化消散。
- **自定义 closure**：`Custom(handle)` 指向用户 WESL closure，经共享材质扩展点注入，可实现任意 BxDF / 传递函数（如虹彩、薄膜干涉、屏幕扭曲特效），编译进 draw kernel。
- **一致性保证**：混合与自定义都走同一属性/绑定契约与 OIT/motion vector 接线，行为可预测、可回归（§32/§33）。

---

## 20. 体积光照与阴影（6-way / deep shadow / phase）

体积/烟火质感的专章，供 §17/§18 的体积着色调用。

- **六向光照贴图**：预积分/运行期烘焙六个主轴的进出光照到贴片，运行期按主光/环境方向插值，成本远低于逐样本光线步进，质量接近——VFX Graph 与 Guerrilla 均采用。
- **Deep shadow / deep opacity maps**：从光源视角记录沿光线的透过率函数，供烟内部自阴影与相互投影；分层 opacity 采样廉价且平滑。
- **相位函数**：Henyey-Greenstein（可调 g）、双叶前后向散射；NPR 档用离散阶跃替代得卡通带状阴影。
- **接收/投射场景阴影**：粒子接收方向光 shadow map / VSM，也可向场景投体积软阴影（高档）。
- **体积雾/大气耦合**：粒子密度注入 froxel 体积，统一参与场景体积散射与消光，避免"粒子与雾两套光照"割裂。
- **光追增强（可选）**：Solari 提供体积受光可见性与 bounce 色（§22）。

---

## 21. Motion Vector 与时序集成（TAA / 上采样）

次世代抗锯齿与上采样（TAA / TSR / 时序上采样）要求所有可见几何写正确的运动矢量，粒子不能例外，否则运动粒子会拖影或被时序滤波抹糊。

- **每粒子 motion vector**：保存 prev_transform / prev_position（§5.2），draw kernel 输出当前与上帧裁剪空间位置差；Sprite/Mesh/Ribbon/Beam 均支持。
- **flipbook / UV 动画的时序处理**：快速变化的 flipbook 标注为"时序不稳定"，供上采样器降低历史权重，避免鬼影。
- **响应式/半透明遮罩**：向时序上采样提供 reactive mask，让高频粒子少吃历史、减少拖尾。
- **与 §12 OIT 协同**：半透明粒子的 motion vector 用于时序合成时的历史重投影。

效果目标：高速火星、飘带、烟在 TAA/上采样下清晰不拖影，静止时无抖动。

---

## 22. 光追碰撞与受光（Prism 光线查询服务）

- **光追碰撞**：per-particle 沿运动方向发短射线查询 Prism 的场景光线查询接口，命中即碰撞/反弹。作为**可选高质量档**，普通档回退 SDF/depth；不将具体 RT 实现作为粒子 crate 依赖。
- **光追受光/阴影**：粒子（尤其烟/体积）向光源采样可见性，输出可供共享 Prism 光照/材质系统消费的软阴影与间接光输入。PBR 与 NPR 均可消费（NPR 以风格化映射呈现）。
- 硬件不支持光追时自动降级；作为可选依赖，不阻塞核心管线。

---

## 23. GPU→CPU 反馈（gpu_readback）

- 少量高价值事件（首次落地/命中角色）压缩后经 `gpu_readback` **异步回读**，触发 gameplay/音效，多帧延迟容忍、不阻塞。
- 统计计数（alive/spawn/溢出/耗时）回读用于诊断 HUD 与预算控制。

---

## 24. CPU / GPU 双模拟

- **GPU 模拟**（默认）：大规模、无需 CPU 交互。
- **CPU 模拟**（回退/特殊）：小规模、需 gameplay 交互（拾取回调）、或无 compute 平台。使用 Prism task 系统并采用 SoA。
- 编译器对同一图 IR 产出**两套后端**（WESL kernel / Rust SIMD 循环），语义一致由 §29 保证。

---

## 25. 数值积分与稳定性

- 积分器可选：Semi-implicit Euler（默认，稳定廉价）/ Verlet（约束）/ RK2（高精度）。
- **子步进(substepping)**：物理向特效固定 dt 多子步，避免穿透与不稳定；XPBD 约束同样子步。
- **CFL/夹紧**：速度/位移夹紧防爆；流体平流遵守 CFL。

---

## 26. 模拟空间与大世界

- **模拟空间**：Local（随 transform，手持火把）/ World（脱离父物体，尾迹）/ Hybrid（spawn 用 local，update 用 world）。
- **大世界重定位**：origin rebasing，仿真用相对相机/区块坐标，避免远距离浮点精度崩溃。

---

## 27. 属性压缩与带宽优化

- 位置 fp16/相对量化，颜色 RGBA8，法线 oct-encode，年龄归一化 fp16——按语义选编码，编译器生成打包/解包代码。
- 百万粒子瓶颈通常在带宽；量化 + 按需分配（§5）叠加显著降带宽。
- 着色属性（法线/粗糙度）仅在对应 ShadingModel 启用时分配并量化。

---

## 28. 伸缩性与平台档案

- **质量档位**（Low→Ultra）矩阵：全局粒子上限、是否 GPU 排序/OIT、碰撞方案(depth/SDF/光追)、网格流体分辨率、体积光照档(六向/光线步进/光追)、着色档(Unlit→PBR+全高级特性)、渲染器精简。
- **平台覆盖**（PopcornFX 式）：每平台/每档覆盖 emitter 的 spawn rate、capacity、更新频率、ShadingModel 降级（如移动端把体积 PBR 降为六向近似或 Unlit）。
- **运行期降级**：超预算按 (优先级, 屏占比, 距离) 排序：降 spawn → 关排序/OIT → 降体积分辨率 → 简化着色 → 降更新频率(每 N 帧) → 剔渲染器 → 暂停仿真。
- **全局预算**：粒子/显存/GPU 时间三重预算，对接 §23 计数反馈闭环与 §32。

---

## 29. 确定性与网络

- **Hash-based 无状态 RNG**：`hash(particle_id, global_seed, stream_id, frame)`，GPU/CPU/跨后端一致。
- **确定性模式**：固定 dt + 固定种子 + 稳定 Stage 顺序，支持回放/录制。
- **网络**：表现层默认不参与同步（省带宽）；需同步的少量粒子走 CPU 确定性路径。

---

## 30. 资产格式与作者工作流

- **`.ember`**：图 + 参数 + 渲染器配置 + ShadingModel 设置；当前资产 codec 使用版本化二进制编码，未知字段/版本由校验与迁移链处理。
- **模板与继承**：System/Emitter 继承模板并局部覆盖（Niagara Parent Emitter），改模板批量生效。
- **暴露参数**：作者标记可外部驱动参数，运行期由 gameplay/材质/时间线绑定。
- **点缓存/属性贴图**：从 Houdini/外部烘焙点云或属性纹理驱动初始状态。
- **材质/着色预览**：编辑器内切 PBR/NPR/混合实时预览，含光照环境切换。
- **Module 版本与迁移**：Module 带版本号 + 迁移函数，升级不炸旧资产。
- **热重载**：改图/改着色 → 重编译 kernel → pipeline_cache 换管线，运行时无缝替换。
- **调试**：单粒子追踪、Stage 逐帧步进、力场/网格/包围盒 gizmo、每 Stage GPU timestamp，接入 Prism 诊断与调试服务。

---

## 31. Prism 集成层：API 与渲染图接线

- **Extract**：通过 Prism ECS 与 RenderApp 边界抽取实例 transform、user_params、playback、shading_override。
- **Prepare**：分配/复用 GPU 缓冲，写 uniform（dt/time/camera/property binders），备 bind group（复用 combined_bind_group / material_bind_groups 思路）。
- **Simulate Node**：渲染图新增 `EmberSimulationNode`（ComputePass 序列），置于主 pass 前。
- **Queue/Phase**：每种渲染器×ShadingModel 生成 phase item，接入 Transparent3d/AlphaMask3d/Opaque3d 与共享 OIT，走 indirect draw；写 motion vector 到 prepass 目标。
- **Shader**：通过 Prism shader/compiler 接口生成并验证 WGSL/WESL，复用 Prism view/math/材质 closure/光照/阴影接口。
- **Pipeline 缓存**：compute 与 draw 管线走 Prism pipeline cache/specialization 接口，异步预热避免卡顿。

面向用户的最小 API（示意）：
```
app.add_plugins(ParticlePlugin::default());
commands.spawn((
    ParticleSystemInstance::from_asset(asset_server.load("explosion.ember")),
    Transform::from_translation(pos),
));
```

---

## 32. 性能预算与效果验收

> 以下帧时间/显存数字为**设计目标（design target），非实测**。实测须在目标硬件用 §33 基准闭环校准。

**帧时间预算（单帧，桌面 Ultra 档，仅供设计对齐）**

| 阶段 | 目标预算 | 说明 |
|---|---|---|
| 仿真（100 万粒子 per-particle） | ≤ 1.0 ms | indirect + persistent-thread |
| 网格流体（128³ 烟，含压投影） | ≤ 1.5 ms | Jacobi 近似档 |
| 排序（可见半透明） | ≤ 0.4 ms | one-sweep radix，仅可见 |
| 剔除 + 包围盒 | ≤ 0.2 ms | HZB + reduction |
| 体积着色（六向档） | ≤ 0.8 ms | 六向插值，非逐样本步进 |
| draw（含 PBR/NPR closure） | ≤ 1.5 ms | indirect draw + OIT |
| **合计目标** | **≤ ~5.5 ms** | 与主渲染 async overlap 后净增更低 |

**显存预算**：百万粒子在按需分配 + 量化下目标 < 数十 MB 量级（取决于启用属性/着色档）。

**效果验收（分档）**
- **PBR**：物理烟火在直射/背光/环境下响应正确、边缘散射辉光、内部自阴影层次；火焰黑体渐变物理可信；折射/热浪不穿帮；与场景 GI/雾/阴影统一。
- **NPR**：轮廓干净无锯齿、色阶分明、能量 SDF 形状锐利分辨率无关；吃得到场景阴影/GI 但以风格化呈现；速度线/冲击环打击感到位。
- **混合/自定义**：Emitter 级与单粒子级混合过渡平滑、weight 驱动可控；自定义 closure 行为可回归。
- **时序**：高速粒子在 TAA/上采样下清晰不拖影，静止无抖动（motion vector + reactive mask 生效）。
- **稳定性**：容量溢出、free-list 竞态、事件背压、compaction 正确性无崩溃；确定性模式可复现。

---

## 33. 质量与可信度基础设施

- **Golden image 回归**：确定性模式渲染比对；PBR/NPR/混合各留基准场景。
- **性能基准**：接入现有 `benches/`，跑 1e5/1e6/1e7 粒子仿真+渲染耗时与显存，防回退；各着色档分别基准。
- **数值一致性**：GPU vs CPU 求解同图，误差阈值内一致（可移植 compute 桶可 CPU golden；RT traversal 不可）。
- **压力/边界测试**：容量溢出、free-list 竞态、事件背压、compaction 正确性、OIT 层数溢出。

---

## 34. Crate 拆分与落地形态

```
prism_particle        用户 API / Asset / Emitter 与 CPU reference runtime
prism_particle_graph  图 → IR → Prism shader codegen / 活跃性分析 / 着色特化 key
prism_particle_render Prism RHI/RenderGraph 节点 / GPU 缓冲 / indirect / OIT / MV 接线
prism_particle_tools  (可选) 图编辑器 / 预览(含着色预览) / 性能 HUD
```
依赖方向：`tools → particle → {particle_graph, particle_render} → prism_app/prism_ecs/prism_render_*`。运行时不得依赖 Bevy crates；新代码落在 `pkg/` 下对应 Prism crate。

### 34.1 当前源码实现状态（2026-10-28）

本节是当前共享工作树的源码清单，不是编译、物理 GPU、图像或性能验收结论。上面的 crate 拆分是目标形态；实际实现目前分布在 `prism_render_architecture`、`prism_particle_app`、`prism_particle_render`、`prism_render_gpudriven` 和 `prism_render_app`。§1–33 的目标设计不能据此整体标记完成；验收入口和证据边界统一见 §39。

| 能力 | 当前代码位置 | 源码可确认的实现与边界 |
|---|---|---|
| CPU reference runtime | `pkg/prism_render_architecture/src/particle/runtime.rs`、`pkg/prism_particle_app/src/lib.rs` | 固定容量池、rate/burst、确定性采样、积分/力场、寿命回收、溢出计数及活跃槽位迭代；CPU runtime 的固定步推进、主世界 snapshot 和可复用容量的 secondary-world projection 已有代码。CPU snapshot 是 GPU lifecycle 的 bootstrap 来源，不是运行中 GPU pool 的逐帧权威。 |
| 二进制资产与 registry | `pkg/prism_render_architecture/src/particle/{authoring,asset_registry}.rs`、`pkg/prism_render_app/src/particle{,/graph_compile}.rs` | `.ember` little-endian codec v2、显式 `ParameterTarget { resource, field }`、校验/迁移、revision-aware 资产与编译图 registry、旧结果拒绝及编译失败保留上一版；RenderApp 消费 `GraphAssetRef → CompiledGraph`。作者 GraphIr/module/DataInterface 已进入有界后台编译与 revision 校验发布，提取共享不可变 `Arc<CompiledGraph>`；完整变体调度和资产工作流仍须完成，作者编译与 GPU materialization 的边界见 §39.4。 |
| Graph → WGSL 与资源 ABI | `pkg/prism_render_architecture/src/particle/{compiler,modules}.rs` | 图校验、稳定拓扑序、活跃 SoA、属性 current/previous/write 契约、模块资源 binding 重分配、DataInterface 函数合并、曲线 LUT、dispatch/iteration 计划及 frame-parity ping-pong 选择；typed uniform 编码支持 scalar/vec3/color/i32/u32-backed bool。编译器不等于全部内置模块与生产图效果已验收。 |
| 着色 closure codegen | `pkg/prism_render_architecture/src/particle/{shading,shading_closure_codegen}.rs` | `ShadingProgram` 描述之外，`ShadingClosure::emit_wesl` / `emit_shading_closure` 已生成 Unlit/PBR/NPR/Custom 调用、Hybrid 双 lobe 与 `blend_shading`，按 footprint/服务声明并去重属性、光照和 deep-opacity bindings。此层生成源码片段，不提供完整共享 closure 实现、真实服务资源或固定 surface draw 的生产接线；不能据此宣称 PBR/NPR/Hybrid 画面已通过。 |
| 编译图 GPU 资源与帧图接线 | `pkg/prism_render_gpudriven/src/ember.rs`、`pkg/prism_render_app/src/{particle,frame}.rs` | uniform/dispatch buffer、按设备 alignment 排列的持久属性池、双 parity bind group、动态 shader/pipeline、参数/属性范围更新及 RenderGraph compute 接线；caller-owned storage/curve/texture registry 有 slot/revision/type 校验和 refresh/import。owner texture 通过 `FrameGraphTextureImports` 携带真实描述/状态并复用匹配 view；depth texture binding ABI 已有实现。owner 在新设备上的外部资源重建、depth/texture RenderApp 端到端验收仍需专项验证。 |
| GPU simulation | `pkg/prism_render_gpudriven/src/gpu_simulation.rs`、`gpu_simulation/scan.rs`、`src/shaders/particle_sim_stages.wgsl` | `GpuSimulationStage::new` 返回 `Result`，在分配前校验容量/设备限制；spawn 空闲槽排名、事件稳定截断和存活压缩使用 64-wide 分层扫描，O(C) 工作量、O(log₆₄ C) dispatch 深度，不再是固定五个 dispatch。一次性 `initialize_particles` 与逐固定步 `upload_inputs` 分离。`GPU_PARTICLE_STRIDE` 为 **64B**，含 RibbonId、u64 birth、topology flags；renderer input 是独立 **48B** ABI。当前布局的仿真/扫描/checkpoint 定向验证见 §39.2，不代表完整渲染链验收。 |
| simulation → renderer bridge | `pkg/prism_render_gpudriven/src/particle/simulation_bridge.rs`、`src/shaders/particle_simulation_bridge.wgsl` | 消费持久 `GpuSimulationGraphOutputs` handles，在 GPU 上完成事件标记、emitter 计数/前缀扫描、分组 scatter、exact input count 和 route table。CPU 注册 emitter identity/route；CPU `active_start/particle_count` 仅是诊断/初始化容量信息，帧内实际范围来自 GPU route table。转传 simulation 的 RibbonId/birth/topology，输出 **48B** `ParticleRenderInput`；正常渲染链不读回或整池回灌 CPU。 |
| renderer matrix | `pkg/prism_render_gpudriven/src/particle/renderer_matrix.rs`、`src/shaders/particle_renderer_*.wgsl` | Sprite/Mesh/Ribbon/Beam 已有 cull/sort/compact/indirect 与对应 raster，Mesh 支持经校验的自定义顶点/索引上传；Light/Decal/Volume 有 auxiliary compute 路径。逐 emitter consumer 读取 GPU route table，各自拥有工作缓冲、材质 uniform、排序与 indirect draw。此处的窄材质/auxiliary 输出不等于共享 PBR/NPR/OIT 或场景 light/decal/volume 的生产集成。 |
| 主世界 simulation inputs → RenderApp | `pkg/prism_particle_app/src/lib.rs`、`pkg/prism_render_app/src/{particle,plugin}.rs` | 主世界配置/组件、固定时钟、seed、lifecycle、压缩 journal、预算与错误状态均已提取；prepare 提交尚未消费的固定步，帧图导入驻留仿真输出，再执行 bridge→逐 emitter renderer。不是每帧空 forces/colliders/default params；初始化后不逐帧上传整个 CPU pool。详见 §34.2 的恢复限制。 |
| 有界后台构建 | `pkg/prism_render_app/src/particle/{graph_compile,pipeline_build,ember_build}.rs` | 作者编译在主世界接收不可变源码，在后台完成 GraphIr/module/DataInterface→验证过的 WGSL，队列/阶段/模块/接口/输出字节有界，revision/ticket 校验后原子发布。固定 simulation/bridge/renderer 管线至多一个在途构建；编译图 GPU materialization 按 revision/外部绑定/device generation 校验发布，持有 owner lease，默认上传先暂存再由 render queue 提交。初次待构建不阻塞 prepare，替换失败保留旧版；两阶段接线不等于完整变体特化与资产工作流全部完成。 |
| 主世界 renderer/material 作者接口 | `pkg/prism_particle_app/src/render_authoring.rs`、`src/lib.rs` | `ParticleRendererComponent { renderers: Vec<ParticleRendererConfig> }` 提供有序、非空的多 consumer 列表；每项独立选择 Sprite/自定义 XYZ Mesh/Ribbon/Beam、sort 和 `ParticleMaterialStyle`。style 含 scale、softness、depth_fade_distance、HDR tint 与 ribbon_width；有限值/范围、Mesh 索引及 strip identity 冲突在提取阶段校验。同一 emitter 的 Ribbon/Beam consumer 必须共享 RibbonId。配置随 lifecycle 冻结，普通组件编辑不隐式重置 GPU pool，需新 lifecycle 采纳。支持三维顶点不等于完整 Mesh 资产/共享材质作者系统。 |
| 正式 RenderApp route/material 与 Fabric | `pkg/prism_render_app/src/particle.rs`、`pkg/prism_particle_render/src/` | 作者配置进入 lifecycle bootstrap 与 spawn source；每个 emitter 只有一条 bridge route/共享仿真池，按作者顺序展开多个独立 material、工作缓冲、排序与 indirect draw，Mesh 顶点/索引实际上传。正式帧图消费 GPU route table；Fabric 发布容量包络/资源角色，consumer identity 为 `(object_id, renderer_index)`，不将 CPU snapshot 数量或包络冒充 GPU exact count。已有定向测试与 headless 示例源码，当前快照执行结论仍待主线记录。 |
| Particle publication → SceneFabric runtime | `pkg/prism_render_scene/src/particle/fabric.rs`、`pkg/prism_render_scene/src/fabric_runtime/tests/particle_bridge_gpu_tests.rs`、`pkg/prism_particle_render/src/transport.rs` | 当前适配器消费带 device generation/lease 的 `ParticleFabricSceneTransport`，只解析同一资源表发布的真实 `BufferId`，将 live stream/alive `Buffer` 作为 `ImportedBuffer` 导入 SceneFabric，并以真实 bind group/pipeline 记录 bridge→renderer 的共享 recorder 路径；dispatch 元数据会校验 stream/alive 身份。空 publication 立即完成，非空 publication 通过 Bevy `RenderQueue::on_submitted_work_done` 退休 producer completion。2026-10-28 定向 `prism_render_scene` 测试 55 项通过，包含真实 GPU bridge→render→retirement；尚未等同于完整 RenderApp producer/bind-group 创建、全 renderer matrix、视觉 golden 或规模性能验收。 |
| 旧 API 与依赖边界 | `pkg/prism_render_gpudriven/src/particle.rs`、上述粒子 crates | 旧 `ParticleStage` / `ParticlePipelineCache` 已删除，当前路径是 simulation→bridge→renderer，不再保留旧切片缓存的完成声明。`prism_particle_render` 承载无 Bevy 的 snapshot/Fabric 数据合同；旧 scene adapter 的兼容 re-export 不证明整个 `prism_render_scene` 无 Bevy。本轮未重跑依赖树，完整依赖闭包仍须持续门禁。 |

#### 渲染输入与 Ribbon/Beam 的 ABI 边界

`ParticleRenderInput` 为 48B：前 32B 是 center/radius、depth、particle index、event flags、emitter ID；offset 32/36/40/44 分别为 RibbonId、birth low、birth high、topology flags。仿真池是独立的 64B ABI，不能因为两个布局均含拓扑字段而共用 stride。GPU spawn 代码为复用槽位分配新的 birth，并保留显式 emitter/strip identity；bridge 转传这些字段。Ribbon/Beam 必须消费有效 topology，不允许把 pool index、compaction/scatter 顺序或深度顺序伪装成出生顺序。

当前 CPU runtime 的 `ParticleRecord.birth_sequence` 是独立于 particle ID/池槽号的真实 u64 出生身份；RenderApp bootstrap 在 `GpuParticle::live(...).with_ribbon_topology(...)` 中传入作者 RibbonId 与该 birth。GPU spawn 延续真实出生序列，槽位重用获得新 birth，bridge 转传元数据，Ribbon/Beam 按 emitter/RibbonId/birth 排序并拒绝缺失或非法拓扑的连接。真实 bootstrap、GPU spawn→bridge→strip 及槽复用回归已有源码，不再列为“仅 ABI、无正式路由”；跨 emitter/strip、birth 高位/耗尽、scatter 和 stale tail 等当前快照仍须验收，完整弧长 UV、断裂策略和 tessellation LOD 不能由此视为完成。

#### 原生相机、软粒子与 HDR/depth 合成

`ParticleMaterialStyle` 与 GPU `ParticleSurfaceMaterial` 均有有限、非负的 `depth_fade_distance: f32`，默认 `0`（关闭），与 UV 边缘的 `softness` 不同。Sprite/Mesh/Ribbon/Beam 的 HDR `fs_depth` 路径使用单采样 `Rgba16Float` 色附件和只读 `Depth32Float` 场景深度；真实 depth texture 必须同时具备 `TEXTURE_BINDING | RENDER_ATTACHMENT`。scene depth 通过 RenderGraph 持有的 group 1 / binding 0 绑定，生命周期延续到 recorded graph 释放；深度测试为 GreaterEqual，不写 scene depth，只有 color 推进 SSA。

正式相机从 `ExtractedSurfaceViews` 与 `GlobalTransform` 提取，使用真实 viewport、clip/world 逆矩阵及去 scale 的相机基底，拒绝非法/含 shear 的变换；无相机不退回测试投影。原生深度分支沿同一 viewport ray 反投影 scene/particle depth，以相机 forward 上的世界空间距离衰减 alpha，支持透视及无限远 reversed-Z 的矩阵表达。显式 fixture 仍可选择 **linear reversed-Z、clip w=1** 的测试映射，但不能将其限制外推到正式路径。clear depth=0 表示没有场景表面，fade=1；关闭 fade 不关闭深度测试。真实相机/多视图/场景深度的完整物理与视觉矩阵仍须验收。

该路径只衰减 alpha，不再次乘 HDR RGB；当前 straight-alpha RGB 混合、alpha REPLACE 的附件语义也不等于 over 合成 alpha。独立无深度 `fs` 不执行软深度衰减。已有深度重建代码不等于共享 OIT、生产材质或完整软粒子视觉验收完成；对应物理回归入口见 §39。

#### 原生 headless Mesh + strip 示例

`pkg/prism_render_app/examples/native_particles.rs`（用法见同目录 `native_particles.md`）已有不依赖 Bevy/窗口的固定步 runner：一个 `ParticleSimulationSource` 附两个 consumer，自定义 HDR Mesh 三角形 + Ribbon 或 Beam，共享非零 RibbonId。空 bootstrap 经固定步提取、`ParticleGpuState::prepare_gpu_snapshot`、`append_gpu_to_graph`，执行真实 simulation→bridge→多 consumer raster；CPU 不上传 renderer inputs 或伪造 live ranges。

示例提供实际 indirect/visible stream、birth 顺序/死亡/槽复用和 HDR 像素的读回检查，并输出 `scene.pfm`、`preview.ppm`、`frames.csv`、`report.txt`。入口为 `cargo run -p prism_render_app --example native_particles -- --strip ribbon --output /private/tmp/prism-native-ribbon`，切换 `--strip beam` 可选 Beam；输出目录须不存在，失败不静默跳过。它直接使用生产 GPU 集成点，不是安装完整 `PrismRenderPlugin` 的窗口/交换链示例，也不是性能 benchmark。源码存在不代表本轮已执行或已有视觉 golden；正式窗口应用、完整资产工作流与生产场景验收仍待交付。

### 34.2 固定步、生命周期与有界恢复政策

- **输入来源**：`ParticleSimulationConfig` 提供 capacity/seed/enabled/paused、forces/colliders 和 simulation params；组件 `ParticleForceComponent` / `ParticleColliderComponent` 追加输入，按 entity bits 稳定排序。dt 来自 `EngineClocks` 的 fixed timestep；seed 混入力场 turbulence 的 local seed，不代表 spawn 已实现随机分布。
- **生命周期**：capacity、seed 或显式 `reset()` 改变时创建新的 immutable lifecycle/bootstrap；普通 CPU emitter snapshot 更新不会覆盖运行中的 GPU pool。初始化允许一次 dt=0、无 forces/colliders 的整理提交以生成 compact/control，不能将它误写为“每帧上传空输入”。后续 prepare 仅上传并提交尚未消费的固定步。
- **暂停与时钟**：暂停/禁用停止捕获新固定步，禁用同时撤销渲染绑定；暂停不把已有历史重新计为新步。已捕获的待处理输入按绝对 step cursor 至多消费一次；零固定步的渲染帧仅使用驻留输出，不重复仿真。恢复追赶时冻结新的 GPU input clock，未追上前隐藏粒子绑定；这不是丢步后追求实时墙钟同步。
- **预算**：相同输入按连续 segment 的绝对 end-step 压缩，默认 `max_history_segments=4096`、`max_recovery_steps=65536`、`max_checkpoint_bytes=256 MiB`、`checkpoint_interval_steps=256`、`max_backlog_steps=128`、`max_replay_steps_per_frame=256`。segment 压缩不降低实际重放步数；扫描 scratch、bridge 和 renderer 的显存不包含在 checkpoint 字节数内。
- **持久 checkpoint 与背压**：异步 readback 在 tick K 提交后、K+1 写入前抓取六个持久 buffer；CPU-owned immutable checkpoint 独立于设备状态。只有校验 lifecycle/ABI/capacity/step 并完成发布后才能裁去其覆盖的历史前缀。预算用尽时暂停捕获新输入并报告背压，不通过淘汰历史撤销恢复资格；readback 失败保留上个 checkpoint 与完整尾部。暂停/禁用/无相机仍轮询完成；同一状态至多一个 readback 在途。
- **设备恢复边界**：新设备恢复最近 checkpoint 的 pool/control/active/events/cursors，重建派生 offsets 后有界重放完整日志尾部；恢复后不再执行 bootstrap 或 dt=0 整理以覆盖快照事件。失效 lifecycle/generation 的 ticket 不发布。无 readback 能力或持续失败会达到有界背压，不承诺继续实时推进。定向恢复测试已有结果（§39.2）；任意时长故障注入、跨设备/平台及完整应用恢复仍须验收。显式 reset 丢弃旧状态，不算无损恢复。

### 34.3 状态记录口径

此前逐轮追加的切片、缓存、CPU range 和构建阻塞记录已由本节的当前源码清单及 §39 的证据边界替代；旧命令/旧快照通过记录不得外推到当前 ABI 或未执行的测试。历史物理 GPU 子闭环仍可作为对应旧快照证据，但不构成本轮新快照验收。本轮不更新测试通过总数，待主线统一验证后补录。

原生相机提取、XYZ Mesh、作者图异步编译和 compiled-graph GPU materialization worker 已有源码；完整变体调度、应用/视觉/压力验收仍分别列为待交付。多 output/camera 的共享仿真与独立绘制接线正在专项回归，不能以单视图测试替代。

---

## 35. 路线图与验收状态

### 35.1 当前未完成项（截至 2026-10-28）

本节与 §34.1 使用同一源码状态：renderer/material 多 consumer 作者接口、真实 Ribbon bootstrap/正式路由、受限 soft depth、headless Mesh+strip 示例、三种 benchmark workload 和 closure codegen 均已有实现，不属于待从零补齐的功能。以下仅列剩余生产实现或验收任务；“已有源码、待验证”不等于“未实现”，源码、Null RHI、物理 GPU、视觉/压力验收必须分别报告：

- **M0/M2 应用与资产工作流**：完整变体特化调度、完整资产工作流、窗口/交换链应用、owner texture/depth 的 RenderApp 端到端验证和外部资源设备恢复。作者图有界异步编译、主世界多 consumer renderer/material 作者接口、headless Mesh+Ribbon/Beam 示例、固定 GPU 管线有界后台构建和正式帧图接线已有源码，不再列为缺失；作者编译的定向证据单独记录在 §39.4，不外推为完整应用验收。
- **M1 生命周期与恢复**：checkpoint＋完整 journal tail＋有界背压已有实现及定向证据，不再列为缺失。仍需完整 RenderApp 长时间运行、反复设备故障/恢复、暂停/禁用/reset/seed/capacity、零步帧、预算与溢出的硬件矩阵；不能把单个 GPU checkpoint 测试或 reset 当成任意时长恢复通过。
- **M1/M4 拓扑与路由**：64B simulation→48B renderer 的 ABI/预算/readback 全链重跑，以及跨 emitter/strip、槽位重用、birth 高位/耗尽、scatter 置换与 stale tail 的当前快照回归。真实 RibbonId/u64 birth bootstrap、正式 Ribbon/Beam 路由和多 consumer 已有接线与测试源码；GPU route-table 已是实际 draw count/range 来源，剩余任务不是补造 bootstrap birth 或重新实现 CPU ranges 消费。完整条带 UV/断裂/LOD 等生产几何能力仍须扩展与验收。
- **M3 力与碰撞**：已有 force library、积分器和解析碰撞 parity 源码/旧快照子系统证据；新 ABI 快照仍须重跑。纹理 depth/SDF、光线查询的真实场景服务输入、事件/数据通道消费和烟火/瀑布/碎片场景仍待实现或验收，不把解析 collider 合同等同于这些服务。
- **M4 生产渲染器**：四种 surface raster、XYZ Mesh、原生相机与透视深度重建、Light/Decal/Volume auxiliary compute 已有源码。仍缺完整 Mesh 资产/共享材质消费、共享 OIT target/resolve、motion-vector pass，以及 auxiliary 输出到真实场景消费者的完整生产路径。当前相机/多 output/camera、四种 surface 交界淡出、关闭 fade、HDR/alpha 与只读 scene depth 的完整物理/视觉矩阵仍需验收。独立 material/tint 和交界淡出不等于 PBR/NPR closure 完成。
- **SceneFabric RenderApp producer 接线**：`prism_render_scene` 侧的真实 resource import、bind-group metadata 校验、共享 recorder 和 queue completion 已形成可编译/可测试的最小消费闭环；仍需把正式 RenderApp 的 publication 生产、同设备 bind-group/pipeline 创建和 host generation 配置接入完整应用生命周期，并补多视图、设备恢复、视觉 golden 与长期压力验收。当前 adapter 不创建替代 BufferId、pipeline 或独立 queue。
- **M5–M8 着色与体积**：已有 Unlit/PBR/NPR/Custom/Hybrid closure 调用及按需 binding codegen，不应仅记为合同。仍须完成共享 closure 实现/服务资源与 draw kernel 的生产接线、聚类受光、GI/阴影、NPR ramp/描边/速度线、混合/自定义着色、六向光照、deep shadow、phase function 与体积雾耦合的完整 GPU/场景验收；字符串代码生成不替代实际受光画面。
- **M9 高级求解器**：通用 Simulation Stages、邻域网格、不可压缩流体、涡量/燃烧、XPBD/VBD 粒子约束及 Data Channels 的完整 GPU 路径；已有 CPU 合同/编译计划不替代求解器验收。
- **M10 次世代服务**：Prism 光线查询碰撞/受光、HZB 剔除、GPU→CPU gameplay 反馈、平台档案与完整设备兼容矩阵。
- **验收与规模门禁**：已有真实 GPU simulation→bridge→renderer 的 `10^5/10^6/10^7` ignored benchmark，支持 `imported_sprite`、`recycled_ribbon`、`recycled_beam`，后两者含 GPU 出生/死亡/槽复用和 u64 birth 读回，不再记为“只有导入 Sprite”或“无基础设施”。当前快照执行、目标容量/内存预算、P50/P95/P99、golden image、完整 renderer-matrix 与容量/竞态/背压/compaction/OIT 溢出压力结果仍待补录。CPU 墙钟不能冒充 GPU timestamp，估算/已知分配不能冒充实际 VRAM residency。

### 35.2 里程碑边界

| 阶段 | 当前源码进展 | 尚需交付/验收 |
|---|---|---|
| M0 骨架 | CPU runtime、资产与 ECS/App extract/prepare、作者多 consumer 帧图路径、headless Mesh+strip 示例 | 当前快照/示例执行与视觉验证、正式窗口/交换链应用、完整资产工作流 |
| M1 GPU 核心 | 分层扫描 simulation、输入 lifecycle、GPU bridge/route table、indirect draw、checkpoint＋完整日志尾部/背压 | 全链物理 GPU 回归、规模/压力结果、长期/跨设备无损恢复 |
| M2 图编译 | GraphIr→WGSL、SoA/ping-pong/typed uniforms、GPU graph 资源、external registry/import 与 RenderApp append；作者编译、固定管线与 compiled-graph GPU materialization 有界 worker；不可变编译结果共享提取 | 完整变体特化调度、外部资源恢复、完整资产与图效果应用验收 |
| M3 力/碰撞 | 力场/积分器/解析碰撞及 parity 测试源码 | 新快照回归、真实 depth/SDF/RT 输入、事件场景与 demo |
| M4 渲染器 | 四种 surface raster、XYZ Mesh、三种 auxiliary compute、多 consumer、真实 Ribbon bootstrap、原生相机/透视软深度重建 | 完整 Mesh 资产、场景消费者、共享材质/OIT/MV、条带生产几何及多视图/软粒子物理视觉验收 |
| M5 PBR 着色 | ShadingProgram 与 PBR closure 调用/按需 binding codegen | 共享 PBR/聚类受光、阴影/GI 的 draw 接线、折射与真实画面 |
| M6 NPR 着色 | ShadingProgram 与 NPR closure 调用/按需 binding codegen | 共享受光、ramp/色阶/描边/速度线的生产接线与风格化场景 |
| M7 混合/自定义 | Custom 稳定调用符号、Hybrid 双 lobe/blend 源码生成 | closure 实现/资源绑定、PBR/NPR 混合及自定义 closure 的 GPU 生产链 |
| M8 体积光照 | 描述合同、deep-opacity binding codegen、auxiliary compute 子路径 | 六向 rig/deep shadow/phase/雾耦合的完整生产路径 |
| M9 高级求解器 | CPU 合同/算法及部分 stage 编译基础 | 网格流体/燃烧/约束/Data Channels GPU 场景 |
| M10 次世代 | 设计与验证接口 | RT/HZB/反馈/平台矩阵及生产质量门禁 |

阶段存在源码子闭环不等于阶段完成；匹配设备/场景的实测、图像和压力门禁通过后才可标记对应验收完成。

---

## 36. 关键扩展点清单

- `EmberModule` / `DataInterface` / `EmberForce`：注册 WESL 代码片段。
- `StageKind` / IterationDomain：新增迭代域（如自定义求解器）。
- `EmberRenderer`：新增渲染器类型（含 phase 接线与 WESL）。
- `EmberShadingModel` / Custom closure：新增/替换着色模型，接入共享材质扩展点。
- `IntegratorKind`：新增积分器。
- `SortStrategy` / `CullStrategy`：替换排序/剔除算法。
- `PlatformProfile` / `QualityLevel`：伸缩档位覆盖（含着色档）。
- Asset 序列化与迁移钩子（Prism asset schema/codec）。

---

## 37. 已确定的设计决策

1. **首发图模型**：线性 Module 堆叠作为首发作者模型，IR 保留 DAG 表达能力；作者模型与执行 IR 不耦合。
2. **光追能力**：通过 Prism 光线查询契约作为可选高质量档，默认不要求 RT 硬件或绑定某个 RT/GI crate。
3. **体素流体范围**：先实现可验证的 Jacobi 压力投影与收敛/稳定性测试，再以 multigrid 作为经基准证明有收益的优化路径。
4. **CPU 后端**：作为 reference 与无 compute 回退路径；GPU 与 CPU 语义必须有同一套输入/输出 parity tests。
5. **体积着色默认档**：默认六向 lighting rig；更高档逐样本步进/光追由质量预算按设备能力选择。
6. **NPR 与共享光照**：消费共享光照输入后做风格化映射，不复制独立光照/阴影栈。

---

## 38. 术语表

| 术语 | 含义 |
|---|---|
| System / Emitter | 特效整体 / 一类粒子的发射器 |
| Stage | 有序执行阶段（spawn/update/simulation stage） |
| Iteration Domain | Stage 的 dispatch 依据（粒子/网格/邻域/约束/事件） |
| Attribute (SoA) | 粒子属性，结构分离数组布局 |
| Module | 可堆叠的行为单元，编译为内联 WESL |
| DataInterface | 只读外部数据采样器（网格/SDF/相机/光追等） |
| Data Channel | 跨 system 的命名事件/数据总线 |
| ShadingModel | 粒子着色模型（Unlit/PBR/NPR/自定义/混合），复用共享材质 closure |
| Closure | 共享材质系统的着色函数单元 |
| OIT | 顺序无关透明合成（共享） |
| Motion Vector | 屏幕空间运动矢量，供 TAA/时序上采样 |
| 六向光照 | 预积分六方向进出光照的廉价体积散射近似 |
| Deep shadow / opacity | 沿光线记录透过率函数，供体积自阴影 |
| Phase function | 体积散射角分布（如 Henyey-Greenstein） |
| Vorticity confinement | 涡量约束，补偿数值耗散保烟卷曲细节 |
| XPBD / VBD | 统一约束求解原语（对齐 physics_core） |
| Free-list | 空闲槽栈式分配器 |
| Compaction | prefix-sum 压缩存活数组 |
| Indirect dispatch/draw | 由 GPU 决定线程/实例数的派发/绘制 |
| HZB | 层级 Z 缓冲，用于遮挡剔除 |
| Property Binder | CPU→GPU 参数绑定 |
| Point Cache | 外部烘焙点云/属性贴图 |

## 39. 验收基础设施与证据边界（2026-10-22）

### 39.1 当前可执行入口（源码清单，不代表本轮已执行）

| 入口 | 核查内容 | 不能据此推出的结论 |
|---|---|---|
| `pkg/prism_render_architecture/tests/particle_validation.rs` | CPU 确定性/积分参考、容量/compaction、事件背压、OIT 溢出和结构化报告；ignored CPU pool benchmark；CSV readback parity 与 PPM golden 门禁 | CPU 测试不是物理 GPU parity；外部 CSV/图像门禁无真实产物不能判通过；CPU compaction benchmark 不是 GPU simulation+render benchmark |
| `pkg/prism_render_gpudriven/src/gpu_simulation_tests.rs` | 五阶段图序/barrier、force/积分器/解析碰撞 parity、初始化与逐步输入，以及当前 simulation ABI 相关测试 | 旧布局下的硬件通过记录不覆盖新 64B pool/topology，也不覆盖 RenderApp 或场景 depth/SDF/RT |
| `pkg/prism_render_gpudriven/src/particle/simulation_bridge.rs` 中测试 | GPU gather/count/prefix/scatter、route table/diagnostics、input count、设备/ABI/容量拒绝及物理 readback | 单独 bridge 通过不等于完整应用生命周期或 renderer 材质/视觉验收 |
| `pkg/prism_render_gpudriven/tests/particle_renderer_matrix.rs` | 独立 emitter ranges/sort/indirect/material、surface raster/auxiliary dispatch、自定义 Mesh、HDR/reversed-depth；四种 surface 的接触/部分分离/充分分离/后方/clear0、关闭 fade、HDR/alpha 与只读深度不变回归；另有 simulation→Ribbon/Beam 槽复用及 birth/strip/scatter 边界 | 直接构造输入与真实 simulation 入口须分别看待，不能单独证明完整 RenderApp；受限 soft depth 不覆盖通用透视，当前快照仍待主线执行 |
| `pkg/prism_particle_app/src/{lib,render_authoring}.rs` 中测试 | 多 consumer/Mesh/style/共享 RibbonId 校验、作者配置 lifecycle 冻结/reset、配置/fixed dt/seed 提取、bootstrap、相同输入压缩、pause/disable/重复 extract、backlog/历史淘汰和错误可观察性 | 仅主世界/提取测试不证明 GPU 命令、物理恢复或性能 |
| `pkg/prism_render_app/src/particle.rs`、`frame.rs` 中测试 | 作者 renderer/material 进入 bootstrap、多 consumer 共用 bridge SSA 而独立 material/draw、真实 birth 拓扑、容量包络/Fabric、参数保真、插件保留主世界配置、恢复预算撤销/最新 lifecycle、owner texture import；另有物理 GPU input 消费/恢复入口 | 测试源码存在或 Null RHI 图记录不等于当前硬件恢复/图像通过；当前快照编译状态与串行执行结果由主线提供 |
| `pkg/prism_render_architecture/src/particle/shading_closure_codegen.rs` 中测试 | closure 调用片段、Hybrid combine、按需 binding 与去重 | 代码生成断言不证明共享材质/真实光照的 draw kernel 已运行 |
| `pkg/prism_render_app/examples/native_particles.rs` | 原生 headless Mesh+Ribbon/Beam、多 consumer Fabric/indirect/visible/birth/槽复用/HDR 读回入口及 CPU oracle 测试，见 §34.1 | 不是完整插件/窗口应用、视觉 golden 或性能结果；本轮未执行 |
| `pkg/prism_render_gpudriven/tests/particle_gpu_benchmark.rs` | ignored 的驻留真实 GPU simulation→bridge→renderer 规模门禁，容量可选 `100000/1000000/10000000`；导入 Sprite 与持续回收 Ribbon/Beam workload、预热/多样本、状态/route/indirect/HDR 像素及 birth 证据 | 非完整 renderer-matrix、真实碰撞/透明 OIT 压力或 GPU timestamp benchmark；尚无本轮性能数字 |

CSV 门禁通过 `PRISM_PARTICLE_GPU_READBACK` 和 `PRISM_PARTICLE_GPU_DT` 读取真实 GPU 产物与 dt，图像门禁通过 `PRISM_PARTICLE_IMAGE` / `PRISM_PARTICLE_GOLDEN` 读取真实图像；缺少产物不能用 CPU 自算或空图冒充。物理 GPU 验证须启用 `PRISM_REQUIRE_GPU=1`，避免无 adapter 的 skip 被当作硬件通过。

### 39.2 当前验证状态：定向结果与完整验收分离

- 本次仅核对源码并修订文档，不运行 Cargo、物理 GPU 测试或 benchmark，不新增通过数字。主线已报告当前日志中的 `soft_depth_material_preserves_uniform_layout_and_rejects_invalid_distances` 单元测试通过；这是主线提供的定向证据，本次未独立重跑，不覆盖实际深度采样、四种 surface raster 或完整物理 GPU 矩阵。此前各轮的测试数字属于各自旧快照，不能合并为当前总数；待主线提供最终结果再更新。
- 主线已报告旧 gpudriven 快照有物理 GPU 通过记录；**48B renderer input / Ribbon 拓扑及随后 64B simulation pool 的新快照尚待统一重跑**。旧 force/解析碰撞、Ember compute、renderer 子闭环证据不外推到本次布局变更。
- 本轮未编译确认当前构建状态，旧 scheduler 报错及磁盘/adapter 记录不再作为当前阻塞断言；既不由历史失败推断仍失败，也不由源码更新推断构建或硬件测试已通过。
- 当前已有持久 checkpoint＋完整日志尾部，历史预算耗尽改为背压，不能沿用旧版“淘汰前缀后恢复资格撤销”的描述。下面的定向结果不替代长时间、多平台或完整 RenderApp 的无损恢复验收。
- 仍无本轮可发布的完整 RenderApp 视觉 golden、生产场景/平台压力、规模性能或实际 VRAM residency 结论。文档中的预算数字均是设计或显式配置，不是测量结果。

2026-10-22 已独立核对的主线日志如下；每行只覆盖对应过滤器/快照，不合并为整个粒子系统的通过总数。GPU 两行使用 `PRISM_REQUIRE_GPU=1`，不以无 adapter 的跳过充当通过。复现均使用 offline、`-j1`、关闭 incremental/debug info 的任务专用 target。

| 验证范围 | 结果 | 日志 |
|---|---|---|
| `prism_render_gpudriven --lib gpu_simulation` | 27 passed / 0 failed / 0 ignored；包括当前 64B ABI、分层扫描、checkpoint 在 K/K+1 间捕获及恢复后下一 tick 状态 | `/private/tmp/prism-particle-simulation-20261022-r5.log` |
| `prism_render_driver_wgpu --lib async_readback` | 12 passed / 0 failed / 0 ignored（含 6 个物理 GPU 测试）；异步范围校验、队列位置快照、取消及 sticky device-loss | `/private/tmp/prism-particle-readback-20261022-r1.log` |
| `prism_particle_app --lib` | 35 passed / 0 failed；checkpoint 发布、尾部保留、生命周期与背压的主世界测试 | `/private/tmp/prism-particle-app-checkpoint-20261022-r2.log` |
| RenderApp checkpoint 定向过滤器 | 6 passed / 0 failed；受控完成、暂停/禁用/无相机、失效身份/失败结果与恢复 | `/private/tmp/prism-particle-renderapp-checkpoint-20261022-r1.log` |
| `CARGO_NET_OFFLINE=true bash tools/check_particle_dependency_boundary.sh` | 依赖门禁通过；覆盖 all-features/all-targets 与 normal/build/dev 的 Bevy 禁入检查，不替代编译/运行 | `/private/tmp/prism-particle-boundary-20261022-r1.log` |

### 39.3 GPU 规模 benchmark 的口径与执行入口

benchmark 使用全量驻留 shards 处理所选总容量，不能静默降规模；硬件、buffer/binding/dispatch 限制或显式内存预算不满足时必须报错，不能 skip 冒充通过。计时区间为 CPU submission 和 CPU observed completed-frame 的墙钟 P50/P95/P99；当前没有 GPU timestamp query，报告必须明确标记不可用。分配报告区分预算估算、RHI 已知 requested buffer payload 与纹理 texel 估算；后端 staging、驱动分配和实际显存驻留未测。

当前 benchmark 的容量预检、初始化与预算使用共享的 64B `GPU_PARTICLE_STRIDE`，bridge/render readback 使用独立的 48B `PARTICLE_RENDER_INPUT_STRIDE`，simulation control 按 12 words 读取；固定偏移的 readback oracle 对这三个布局值显式断言，后续 ABI 漂移须同步修改。`PRISM_PARTICLE_BENCH_WORKLOAD` 显式选择以下 workload，非法值报错，默认 `imported_sprite`：

| workload | 实际负载与源码门禁 | 边界 |
|---|---|---|
| `imported_sprite` | 一次性导入存活 Sprite，无 spawn/death；力场积分、compact/input/route/visible/indirect 与 shard 容量一致性和像素读回；simulation/render topology tail 为零 | 不覆盖非零 RibbonId/birth 或槽位重用 |
| `recycled_ribbon` | 每 strip 四槽、非零 RibbonId、固定步 GPU spawn/death/reuse，真实 birth 跨 u32 低位进位；持续执行满容量 simulation dispatch、拓扑排序及 Ribbon raster | 活跃占用按周期为 75–100%，不是始终容量等于 live count；无 forces/colliders，重叠不透明 strips，不代表真实透明场景 |
| `recycled_beam` | 同样的四槽生命周期与 birth 门禁，改用 Beam raster 与其像素 oracle | 与 Ribbon 相同的合成负载限制，不覆盖完整 Mesh/auxiliary/OIT 矩阵 |

strip 的小型生命周期读回在每帧计时区间外执行，包含最初实际 GPU birth 跨低位边界、死亡 tombstone 保持身份以及槽复用换新 birth 的检查；预热后的详细证据要求 bootstrap 粒子已全部死亡，读取实际 GPU-born simulation/bridge/visible 数据，检查按 birth 而非池槽/scatter 排序、route/indirect/live count 和 HDR 像素，采样结束再检查各槽 birth 已更新。跨 strip 原子分配顺序不固定，oracle 检查真实 reservation 区间而非伪造固定 claim 顺序。没有逐帧 CPU pool/renderer-input 回灌。这些是可执行门禁，不是本轮结果。

下面是供主线选择预算后执行的命令示例，**本轮未执行**；`4096` MiB 是显式准入预算，不是设备可用显存保证。选择容量后须按当前 ABI 的预检估算与设备实际余量设置预算，不能复用旧 stride 的估算结论：

```sh
PRISM_REQUIRE_GPU=1 \
PRISM_PARTICLE_BENCH_CAPACITY=100000 \
PRISM_PARTICLE_BENCH_WORKLOAD=recycled_ribbon \
PRISM_PARTICLE_BENCH_VRAM_MIB=4096 \
cargo test -p prism_render_gpudriven --release --test particle_gpu_benchmark \
  physical_gpu_simulation_bridge_renderer_benchmark -- \
  --exact --ignored --nocapture --test-threads=1
```

将 workload 改为 `imported_sprite` 或 `recycled_beam` 可选择其余负载；将容量改为 `1000000` 或 `10000000` 可选择其余规模。每个 workload×容量都需要独立通过容量、内存与 readback 门禁后才有可报告结果。默认预热为 Sprite 5 帧、strip 10 帧（strip 至少 10），默认采样 31 帧，可用 `PRISM_PARTICLE_BENCH_WARMUP` / `PRISM_PARTICLE_BENCH_SAMPLES` 配置；逐帧等待完成，queue depth=1，不是流水吞吐测量。`PRISM_PARTICLE_BENCH_MAX_SUBMIT_P99_MS` / `PRISM_PARTICLE_BENCH_MAX_COMPLETED_P99_MS` 是可配置的 smoke 门槛，默认不代表目标硬件性能预算。当前快照编译/执行结果仍待主线验证，不以文档示例替代实际结果。

### 39.4 作者图后台编译与不可变发布

`EmberCompiledGraphAssets::request_compile` 接收 `Arc<EmberGraphSource>`，其 GraphIr、按阶段排列的线程安全 Module 和 DataInterface 在后台执行 `compile_with_data_interfaces`，通过图与 WGSL 校验后才发布。它是作者编译阶段，不是 `ember_build` 中的设备 shader/pipeline、外部资源绑定与上传阶段；`Ready` 仅表示 CPU 编译图已发布，不表示 GPU materialization 或画面已经完成。

- 默认最多跟踪 32 个图，每请求最多 256 stages、1024 modules、128 interfaces，生成 WGSL 发布上限 4 MiB；每次 `poll_compilations` 非阻塞轮询，最多发布一个结果。进程级 permit 限制同时至多一个作者 worker，替换/删除 service 不在帧线程等待插件，也不放大 worker 数量。
- 更新以 source revision 和单调 ticket 区分；同 revision 必须复用同一不可变 source Arc。排队的旧 revision 合并，已经开始的旧结果拒绝发布。取消、删除及外部 registry 写入会使对应待发布结果失效；错误保留上个可用图，显式 retry 避免逐帧失败重编译。
- registry 持有 `Arc<CompiledGraph>`，多实例与参数更新共享同一编译结果，不复制 WGSL、reflection 和 dispatch 元数据。删除/替换图不破坏仍被 render snapshot 或 GPU 构建持有的旧 publication；extract 无相机、无实例时仍轮询编译。
- 预算限制队列基数、声明数量与最终生成字节，不是插件的内存沙箱或抢占式执行器。无法中断不返回的自定义回调，也不保证限制回调内部的临时分配；此时 worker permit 保持占用，状态可观察但不在帧线程等待。

2026-10-22 定向公开 API 回归：`cargo test -p prism_render_app --test ember_graph_compile --offline -j1 -- --test-threads=1` 为 **13 passed / 0 failed / 0 ignored**，日志 `/private/tmp/prism-particle-graph-compile-20261022-r5.log`。覆盖 off-thread module/DI、revision 合并/冲突、取消/句柄复用、外部发布、失败/panic/retry、预算、service 替换、无相机提取、Arc 共享与 reader 生命周期。该结果不代替完整资产/编辑器工作流、变体特化、GPU 生产材质或视觉性能验收。

同日内部状态边界回归：`cargo test -p prism_render_app --lib --offline -j1 particle::graph_compile::tests -- --test-threads=1` 为 **2 passed / 0 failed / 0 ignored**，日志 `/private/tmp/prism-particle-graph-compile-private-20261022-r1.log`。验证外部发布冲突不能覆盖 registry 或显式重试，以及 ticket 耗尽不会修改最新期望源码；不与公开回归合并为整个系统的验收数字。
