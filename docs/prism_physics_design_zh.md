# Prism Physics 次世代物理引擎设计方案

> 面向 Prism 的数据导向、统一求解、多后端物理引擎设计。
> 借鉴 UE5 Chaos、Unity DOTS Physics / Havok、PhysX 5、Jolt、Avian、Rapier，取长补短。
> 本文档为设计规格，不含任何 AI/ML 内容，采用纯经典数值物理路线。

- 版本: v0.7（编码推进中：CPU 核心、Prism ECS 固定步链路与 MPM backend-selectable bridge 已落地）
- 适用引擎: Prism 自有 ECS / 无 ECS 消费方
- 关键依赖: Prism 自有 prism_ecs / prism_math（ECS 适配层）与 wgpu（可选 GPU 后端）；物理 crate 不依赖 Bevy

> 状态口径：本文把“算法/内核存在”“跨层生产接线”“真机验证”“性能验收”分开记录。GPU kernel 或测试文件存在，不等于整个物理系统已经完成；没有真实适配器时，GPU parity 只能记录为 skipped。

---

## 目录
1. 设计哲学
2. 分层架构
3. 核心内核：统一 XPBD 求解器
4. 前沿求解器：多求解器插槽
5. 几何与碰撞检测
6. 仿真管线
7. 后端抽象与 GPU
8. 全物态双向耦合
9. 高级特性
10. 自适应与多分辨率仿真
11. GPU-Driven 持久化管线
12. 异步流水线化仿真
13. 高级几何与鲁棒性
14. 时间操控与网络
15. 可编程性：约束 DSL 与热重载
16. 离线模式（运行时切片与资产管线边界）
17. Prism ECS/App 集成层 API
18. 确定性与联机
19. 质量与可信度基础设施
20. 能力全景（分级）
21. Crate 拆分与落地形态
22. 路线图
23. 关键扩展点清单
24. 动态装配与可构造结构（刚体组装 / 复合体合并 / 可断关节 / 力场驱动）
25. 气动力系统（刚体/多体空气动力学）
26. 关节限位与角色布偶（Swing-Twist 锥限 / 柔韧阻尼 / 布偶稳定）
27. 降阶坐标铰接（Reduced-Coordinate Articulation：Featherstone）
28. 布料/壳体撕裂的拓扑级深化（顶点分裂 / 裂纹前沿 / 穿刺）
29. 术语表

---

## 1. 设计哲学

对标商用旗舰引擎，取长补短，确立四条铁律：

- 数据导向 (DOD)：物理状态通过 Prism ECS 组件与 core world 映射，热数据采用 SoA 布局，并行调度由 Prism App/任务策略负责。
- 统一求解器：刚体/关节/软体/布料/流体使用同一套 XPBD 内核作为主干，而非分裂成多个互不兼容的子系统。这是相对 PhysX(TGS)、Rapier(Impulse) 的关键差异化点，也是全物态耦合的结构性前提。
- 确定性可选：提供 f32 高性能路径 + 定点/软浮点确定性路径，服务联机同步与回放。二者编译期切换，零运行时代价。
- 易用性即 API：默认"零配置能跑"，进阶用户可逐层下钻替换。

设计取舍总表：

| 维度 | Prism 选择 | 理由 |
|---|---|---|
| 求解器 | 统一 XPBD + 子步 | 稳定、刚性高、跨物态统一，代差优势 |
| 内存 | SoA + ECS 组件 | 并行/SIMD 天然对齐 |
| 并行 | Island 分岛 + Prism 任务策略 | 高并行度、确定性可控 |
| GPU | wgpu compute 可选后端 | 与 Prism 渲染后端共享 wgpu 能力，跨平台 |
| 碰撞 | GJK/EPA + SDF + 凸分解 | 覆盖凸/凹/任意网格 |
| 联机 | 定点 + 快照回滚 | 对齐 Unity DOTS 卖点 |
| API | 默认零配置，分层下钻 | 对齐 Prism ECS modular/易用 |

---

## 2. 分层架构

```
Layer 5  作者层 Authoring   (Prefab/编辑器/热重载)
Layer 4  Prism ECS/App 集成层 (Plugin/Component/System, RigidBody/Collider/Joint/事件/Query)
Layer 3  仿真管线 Pipeline   (Broad->Narrow->Solve->Integrate, Island/睡眠/子步/CCD)
Layer 2  核心内核 Kernel     (统一 XPBD + 多求解器插槽, Contact/Joint/Soft/Cloth/Fluid 约束)
Layer 1  几何 & 加速结构     (BVH, GJK/EPA, SDF, 凸分解)
Layer 0  后端抽象 Backend    (CPU-SIMD / GPU-Compute)
```

- 跨语言/后端边界只在 Layer 0 与 Layer 2，其余层稳定。
- 可移植性目标：no_std 友好，wasm 可跑（关闭 GPU/多线程时降级到单线程 SIMD）。当前 core 仍为 std crate，不能将此目标当作已验证能力。
- Layer 0–2 组成“引擎无关内核”，不依赖 Prism ECS，可被服务器逻辑或其他宿主复用。

---

## 3. 核心内核：统一 XPBD 求解器

传统引擎把刚体、布料、软体、流体做成完全不同的子系统，导致跨物态交互难做。Prism 用一套位置约束框架统一它们。

### 3.1 统一状态
一切皆"粒子/刚体节点 + 约束"：
- 刚体：带旋转的 6-DOF 节点（位置 + 四元数姿态 + 线/角速度 + 逆质量 + 逆惯性张量）。
- 软体：四面体网格节点。布料：三角网格节点。绳索/毛发：一维约束链节点。流体：无网格粒子。

### 3.2 约束原语
可组合、可插件扩展的 trait Constraint：
- 接触约束（非穿透 + 摩擦，含 compliance 软硬度）
- 固定(焊接)/距离/球/铰链/棱柱/马达/齿轮关节。`GearJoint` 经 XPBD 路径消费，保留连续转角和传动比/相位，支持 compliance、断裂及 parallel island 路径；齿轮生产场景与 GPU 孪生仍须单独验收。关节可选断裂阈值（见 §24）。球关节 swing-twist 锥限/扭限、关节柔韧与伺服 drive 见 §26；强铰接链可选降阶坐标求解见 §27
- 体积保持（软体）、弯曲/拉伸（布料）
- 密度约束（PBF 流体）

### 3.3 子步 Substepping
每帧拆成 N 个小子步，每子步只做少量迭代（甚至 1 次）。相比"单步多迭代"，能量更稳、刚度更高（参考 Müller 2020, Detailed Rigid Body Simulation with XPBD）。这是相对 Chaos/PhysX 的稳定性优势来源。

### 3.4 Compliance（柔度）
用 compliance 代替 stiffness：数值稳定、与时间步无关。用户直接给"材料软硬"物理量，而非调玄学参数。

### 3.5 求解流程（每子步）
```
1. 预测位置:   x* = x + v*dt + (f_ext/m)*dt^2
2. 约束投影:   for iter in 0..K { 投影所有约束 (Gauss-Seidel / Jacobi 混合) }
3. 更新速度:   v = (x* - x_prev)/dt
4. 速度层修正: 恢复系数(弹性) + 动摩擦
5. 提交状态:   x = x*
```
- 采用图着色分批的混合策略：岛内按约束图着色分组，组内 Jacobi 并行、组间 Gauss-Seidel 串行。
- 接触流形缓存跨帧复用，做 warm-start，收敛更快。

---

## 4. 前沿求解器：多求解器插槽

内核预留 trait Solver + SolverRegistry，按物态/精度自动选择：
- VBD (Vertex Block Descent, SIGGRAPH 2024)：比 XPBD 更适合极刚材料与大形变，无条件稳定、可 GPU 大规模并行。软体/布料高保真档。
- 投影动力学 (Projective Dynamics) / ADMM：预分解系统矩阵，固定拓扑下布料/软体超快收敛。
- MPM (Material Point Method)：网格+粒子混合，用于雪、沙、泥、黏弹、可塑性。GPU 后端一等公民。UE/Unity 均无原生支持。
- FLIP/APIC 流体：比 PBF 数值耗散更低的高质量液体，配表面重建。

同一场景可多求解器共存，通过统一接触层耦合（见第 8 节）。

---

## 5. 几何与碰撞检测（Layer 1）

| 阶段 | 方案 | 借鉴对象 |
|---|---|---|
| Broad-phase 粗筛 | 并行 SAP + 增量 BVH 双模式：动态用 BVH，海量静态用网格/SAP | Jolt / Rapier |
| Narrow-phase 精筛 | GJK + EPA（凸-凸），SDF 采样（凸-任意），专用快路径（球/盒/胶囊） | PhysX / Jolt |
| 复杂网格 | 编译期凸分解（V-HACD 风格）+ 运行时 SDF 场 | Chaos |
| CCD 连续检测 | 保守步进 + 子弹体标记，按需开启 | 全家 |

补充机制：
- 碰撞矩阵 / Layer & Mask：位掩码分层，编辑器可视化配置。
- 触发器 (Sensor)：只报事件不产生力。
- 接触流形缓存：跨帧复用 warm-start。
- 几何资源共享：Collider 内部指向共享几何资源 Handle<ColliderShape>，避免重复内存。

---

## 6. 仿真管线（Layer 3）

- Island 分岛：并查集把相互接触/关节连接的物体分组，岛间完全并行求解。并行度的核心来源。
- 睡眠 (Sleeping)：低速物体进入休眠，从活跃集移除，CPU 归零。唤醒靠接触/关节传播。
- 确定性调度：岛内约束排序稳定化，保证同输入同输出（联机必需）。
- 分阶段并行：Broad/Narrow/Solve 由 Prism 任务策略切片并行；接触对必须按稳定键归并，不能把并行实现本身当作确定性证据。

单帧管线：
```
[收集外力/命令] -> [Broad-phase] -> [Narrow-phase 生成接触] ->
[Island 构建] -> [并行子步求解] -> [速度修正] -> [写回 Transform] -> [触发事件]
```

---

## 7. 后端抽象与 GPU（Layer 0）

- CPU 后端：SoA + SIMD，Island 级并行。目标：万级动态刚体 60fps；该目标仍需匹配硬件与内容的基准证据，不能由单元测试替代。
- GPU 后端（可选 feature）：基于 wgpu compute shader，把粒子/约束批量投影搬上 GPU，服务大规模布料/流体/破碎（十万~百万粒子）、GPU broad-phase（spatial hashing）+ GPU XPBD 投影。
- 后端 trait 化：

```rust
trait PhysicsBackend {
    fn step(&mut self, world: &mut PhysicsWorld, dt: f32);
}
```

CPU/GPU 可运行时切换、可混合（刚体走 CPU、流体走 GPU）。

---

## 8. 全物态双向耦合 (Unified Two-Way Coupling)

商用引擎的老大难：布料穿软体、流体推刚体、沙埋角色往往是假的或单向的。Prism 因为所有物态最终都归约为"节点 + 约束/接触"，可以做真正统一的耦合层：
- 统一接触流形：刚体面 <-> 布料顶点 <-> 流体粒子 <-> MPM 粒子，全部进入同一接触约束池。
- 动量守恒的双向传递：流体浮起木箱、木箱压弯布料、角色踩进雪里留脚印并被减速。
- 并行解耦：耦合在 Island 层解耦并行，仅跨物态岛才串行。

这是相对 Chaos/PhysX 的结构性优势——它们的子系统是事后拼接，Prism 原生统一。

---

## 9. 高级特性

- 破坏系统 (Fracture/Destruction)：预断裂网格 + 运行时 cluster 聚簇分裂，接触冲量超阈值触发。借鉴 Chaos Destruction。
- 力场 (Fields)：空间函数驱动的力/速度/断裂场（爆炸、涡流、引力井、风、浮力），可组合（一等子系统详见 §24.8）。
- 软体 FEM 可选：需要精确材料时用共旋 (co-rotational) FEM，默认走 XPBD 快路径。
- 物理材料图：摩擦/弹性/密度的组合规则表（相加/相乘/取最小），编辑器可视化。
- 毛发/绳束 (Hair/Strand)：UE Groom 级发丝物理，作为一维约束链复用统一内核。
- 气动/浮力：布料受风、刚体受风/升力/推进、物体浮水/浮空，作为力场扩展（刚体与多体气动详见 §25）。

---

## 10. 自适应与多分辨率仿真

- 自适应子步/迭代：按局部误差估计动态调节，高速碰撞区多子步，静止区少。
- 空间 LOD 物理：远处/视锥外物体降级（简化碰撞体、降频、代理刚体、纯动画），近处全解算。
- 降阶模型 (Model Reduction / 模态子空间)：大软体用模态分析压到少量自由度，实时跑巨型可形变体。
- 区域休眠 + 流式：结合大世界分块，未加载区域物理冻结，进出时快照恢复。

---

## 11. GPU-Driven 持久化管线

不止"把某步搬 GPU"，而是状态常驻 GPU、CPU 只发指令：
- 物理状态、BVH、接触对全程留在显存，帧间不回传。
- Indirect dispatch：接触/约束数量在 GPU 上决定并自驱动派发，避免 CPU 回读同步点。
- 与 Prism 渲染管线共享缓冲，物理结果直供 GPU skinning/粒子渲染的零拷贝路径仍属于跨层接线工作。
- CPU<->GPU 仅在需要查询/事件时按需回读（异步、双缓冲）。

---

## 12. 异步流水线化仿真 (Pipelined / Decoupled)

- 物理在独立固定步长线程运行，渲染帧对最近两个物理状态做插值/外推（消除抖动）。
- 三重缓冲状态，读写无锁。
- 游戏逻辑通过命令队列写入（施力、改属性），下一子步统一应用，保证确定性。
- 与 Prism App 的 FixedUpdate 调度对齐，但允许物理频率独立于渲染帧率。

---

## 13. 高级几何与鲁棒性

- 实时 Voronoi 破碎 + 动态重网格化：接触点处即时生成裂纹，而非纯预断裂，配 cluster 层级。
- 连续 SDF 世界表示：任意静态几何统一为 SDF，接触查询 O(1)、天然平滑法线、支持布尔运算世界编辑。
- 精确谓词 + 符号扰动 (Simulation of Simplicity)：消除退化/共面的数值崩溃，工业级鲁棒性。

### 13.1 实时 Voronoi 破碎的 consumer（2026-12-31 已落地）

core 的 `fracture::{config,pattern,voronoi}` 之前只有生成器与一批对抗测试，**没有任何世界消费它**；现在 `prism_physics_ecs::destruction`（`535c2812d8` 抽出 `sync::detach_core_body`、`44b3a1f9bb` 主体、`20d013adc1` 测试）把它接进真实世界。

- **授权**：`Breakable { material, threshold, seed_count, density }`（`FractureMaterial::{Glass,Concrete,Wood}` 只调整 cluster 比例/半径/抖动/分离速度，胞体形状来自共享的 `fracture_convex`）、`FracturePattern { material, seed_count }`、`Impact { point, direction, impulse }`；请求经 `FractureRequestQueue` 推送，结果为 `FractureOutcome::{Fragmented(FractureReport), Refused(FractureRefusal)}`，`FractureReport` 带 `mass_sum_error`/`momentum_error`/`seed`/每个碎片的 `FragmentSpawn { entity, handle, collider, mass, volume, centroid }`。
- **原子性**：校验（纯函数）→ 冲击散布 → 胞体凸包（`ConvexMeshData::from_points` 校验）→ 预算 → 质量/速度规划 → **最后才**移除父体并生成碎片；任何一条拒绝路径都是 no-op，`EveryRejectionLeavesTheWorldByteIdentical` 用世界指纹钉住。碎片是真正的 core body：`insert_convex_mesh` + `convex_hull_shape` + `physics.spawn(BodyDesc{dynamic, mass_properties(density)})`，并同步写入 binding map（存的就是 spawn 用的同一批 f32，故下一次 reconcile 的精确相等检查成立）。
- **预算**：`DestructionBudget { max_fragments_per_body: 32, max_fragments_per_step: 128, max_bodies: 16384, max_collider_shapes: 65536 }`，超限是 typed 拒绝而不是静默降级；15 类 `FractureRefusal`（`NotBreakable`/`BelowThreshold`/`InvalidImpact`/`NoPattern`/`InvalidPattern`/`MissingTarget`/`MissingCollider`/`UnsupportedShape`/`AssemblyManaged`/`AlreadyConsumedThisStep`/`DegenerateFragment`/`FragmentBudgetPerBody`/`FragmentBudgetPerStep`/`BodyBudget`/`ColliderBudget`/`RemovalRefused`）。
- **实测**（300 N·s 打 0.1×1×1 m 静态混凝土墙、密度 700）：8 个碎片、质量 5.16–17.52 kg、求和 **69.99999 kg 对 70 kg**（相对误差 1.1e-7）、规划时动量误差 **9.5e-7 kg·m/s**（对 300）；一个求解步后测得 **−299.85 kg·m/s（−0.05%）**，因为相邻胞体在该步交换接触冲量——规划本身是精确的，测量值包含接触；300 tick × 10 ms 后最快碎片 0.0088 m/s 且最低质心在 −2.0 平面上方；同一场景两个 app 重放得到**逐位相同**的 `WorldHash`、同一请求恒得种子 4366005503892247119 与同样 8 个胞体；碎片再碎（8→7 存活 + 4 子片）把种子数减半并在 `max_fragments_per_step = 2` 时返回 `FragmentBudgetPerStep{requested:4, limit:2}` 且世界逐位不变。
- **必须说明的边界**：碎片目前只是 ECS body（没有 `PublishedMesh`/`artifact_key`，render 侧画不出来）；无碎片寿命/淡出、无 LOD、无剔除、无材质外观；三种材质只是调参预设而非不同破碎模型；碎片再碎没有深度上限（只靠每步/每种子上限）；静态父体按 `Breakable.density` 自造质量，只有 dynamic/kinematic 父体才分真实 core 质量；质量守恒按体积分数，故只精确到网格与胞体体积差（本例 7.6e-6 kg）；`TriangleMesh`/`Compound`/`Plane` 被拒绝而不是被近似。另有一条**在 core 里**复现并被单独立项修复的缺陷：convex hull 落静态 **Cuboid** 时接触法线在质心越过中平面后翻转（薄板上表现为侧向挤出/下沉），见 §13.2。

### 13.2 盒体包含判定与深度恢复（同日定位）

复核结论先记在这里，修复细节见该切片的提交：窄相位在任意深度**都不丢接触**（hull 半 0.25 对静态 `Cuboid` 半 (5,0.5,5) 在 0.05–1.30 m 深度恒为 1 点、穿透值精确），真正的问题是**方向**——质心越过盒中平面后法线由 (0,−1,0) 变为 (0,+1,0)，静态地板开始把物体往下推、并从远侧推出（box/box 在恰好中平面处同样翻转，`Plane` 因为半空间从不错）；同时深度恢复没有速度上限（0.30 m 深 → 单步 +30.0 m/s 弹出），以及 8 碎片堆叠在第 10 tick 就出现 `|vy|max = 6.49 m/s` 而 `detect_contacts` 报 0 对（先被弹出、再自由飞），薄板（2–10 cm）上表现为下沉 1.3–2.7 cm 与 1.8–4.0 m 的横向漂移。修法方向：包含态下按「质心最近的面的外法线」定方向（而不是面法线点积的符号，箱内时该符号退化），恢复速度加 `MAX_RECOVERY_SPEED` 型上限且保证穿透单调递减；该切片必须附最小复现、薄板 600 tick、box/box 与 cuboid/plane 一致性、以及 10k 基准不回归。


---

## 14. 时间操控与网络

- 时间倒流 / 慢放 / 局部时停：基于快照环形缓冲，可对选定 Island 单独缩放时间（子弹时间只对敌人生效）。
- Rollback + 预测：客户端预测 + 服务器权威 + 状态和解，构建在确定性 + 快照之上。
- 状态哈希校验：每帧对物理状态做哈希，联机 desync 自动检测定位。

---

## 15. 可编程性：约束 DSL 与热重载

- 约束编译器 / DSL：用户声明式定义自定义约束（如"保持这两点夹角在 30–60 度且软度 0.1"），编译到 CPU/GPU 内核，无需手写求解代码。
- 物理参数热重载：材料、重力、约束参数运行时改即生效，编辑器滑块实时调参。
- 可视化调试进阶：接触力箭头、约束应力热力图、Island 着色、求解器收敛曲线、GPU 占用火焰图；诊断 UI 适配 Prism 编辑器/诊断契约，当前不视为物理 core 已完成。

---

## 16. 离线模式（最小真实切片已完成）

`prism_physics_core::SimulationDriver` 已完成最小但真实的 Offline/Playback
driver 切片。该切片不是完整的资产管线或编辑器功能，而是可测试的运行时内核：

- `Offline` 每次 `drive` 执行一个离线 frame，通过
  `PhysicsBackend::step_offline(world, dt, OfflineStepConfig)` 传递 bounded
  `substeps` 与 `iterations`，并把结果记录为 `FullStateSnapshot`；帧数、子步数和
  迭代数都有硬上限，达到目标后返回 `Complete`，不会继续求解。
- `Playback(CacheHandle)` 支持注册 bounded、versioned 的 `DriverCache`，每次
  `drive` 原子恢复下一帧完整 world，不调用 backend；目标 world 的 slot/generation
  一并恢复，不要求与回放前相同。缓存帧版本不匹配时返回 `CacheMismatch`。
- `Realtime` 每次 `drive(backend, world, dt)` 执行单次 backend step，并返回 `DriveOutcome::Stepped`。
- 既有 `PhysicsCache`/`Player` 继续负责软体粒子轨迹的量化、插值和回放；driver
  cache 使用完整 world snapshot（`DRIVER_CACHE_VERSION = 3`），包含软体、拓扑、场、铰接和装配状态，并记录 f64 累计帧时间；避免把刚体状态错误地塞进软体 track 格式。不保留旧版本兼容。

软体粒子轨迹的磁盘格式已由 `cache::disk` 实现：`CacheReader` / `PhysicsCache::write_to`
提供版本化编码、分配前预算校验、索引与帧随机读取，以及 header/index/payload
CRC-32 校验（payload 按需校验，完整 `load` 检查所有 payload；CRC 不提供真实性保证）。
这不是整个 `PhysicsWorld` / `DriverCache` 的磁盘资产序列化。当前尚未完成全世界
资产格式、资产系统热重载/流式调度、编辑器 Bake 按钮、软体 `PhysicsCache` 自动
绑定到 world，以及完整的跨版本迁移；不能把软体 cache 的磁盘能力当成这些管线的验收。

### 16.1 两种离线形态
| 形态 | 用途 | 对标 |
|---|---|---|
| A. 离线烘焙 (Bake & Playback) | 昂贵仿真（布料/软体/流体/破碎）离线算好，运行时只回放缓存，几乎零 CPU | UE Chaos Cache / Houdini Vellum / Alembic |
| B. 非实时高精度 (Batch/Headless Sim) | 无渲染下跑高子步/高迭代/FEM，用于影视级、科学计算、数据集生成、CI 回归 | Havok 离线 / Bullet headless |

### 16.2 预留设计
① 后端 trait 扩展（Layer 0）：在 PhysicsBackend 之外预留 SimulationDriver 抽象，区分驱动方式：
```rust
enum DriveMode {
    Realtime,                                                        // 帧驱动，当前默认
    Offline { substeps: u32, iterations: u32, target_frames: u32 },  // 批量高精度
    Playback(CacheHandle),                                           // 只读回放，跳过求解
}
```
`SimulationDriver::drive` 按 `DriveMode` 分派：Realtime 保持单次 backend step；Offline
经 `step_offline` 消费 `OfflineStepConfig { substeps, iterations }`，Playback 逐帧应用
快照。CPU XPBD 离线路径临时覆盖刚体位置迭代数和 live 软体迭代数，结束后恢复实时
配置；不支持迭代求解的 backend/solver 必须在修改 world 前报错，不能静默忽略 iterations。

② 状态可序列化 = 缓存基础（Layer 2）：统一 XPBD 状态本就是纯数据。要求所有物理状态组件实现 Reflect + Serialize——烘焙缓存、快照回滚、确定性回放三者共用地基，一次投入三处收益。缓存格式：
- 关键帧 + 增量压缩（位置量化、变化阈值剔除）。纯经典压缩，不使用任何学习/神经方法。
- 分轨道存储（每个可缓存实体一条 track），支持部分加载/流式。

③ 缓存组件与资源（Layer 4）仍属于后续资产集成：
- PhysicsCache { handle, mode: Record | Playback | Passthrough }
- Bakeable（标记该实体参与烘焙）
- 资源 Handle<PhysicsCacheAsset>（走 Prism 资产系统；热重载/流式加载仍未完成）

④ Headless 运行路径：PrismPhysicsPlugin 预留 .headless() 构造，不注册 Debug/渲染同步 System，允许脱离窗口在 CI/服务器/CLI 跑批量仿真并落盘缓存。与确定性 feature 天然协同。

### 16.3 数据流
```
[运行时] Offline driver ---> bounded FullStateSnapshot sequence (内存)
                                  |
[运行时] Playback driver <--- register DriverCache (逐帧、零求解)
[运行时] 软体 PhysicsCache <-> cache::disk (版本/预算/CRC，按轨道与帧读取)
[后续]   编辑器/CLI     ---> PhysicsCacheAsset 磁盘资产与流式管线
```
软体 `Player` 支持时间缩放、循环和插值。`SimulationDriver::Playback` 保留逐帧完整
快照应用；`DriverCache::sample_at` / `TimedPlayback` 另提供可变帧长时间轴、seek、
暂停、正反倍速与循环，二分查找 O(log frames)，单体姿态采样不分配，整帧刚体显示
投影复用输出容量。播放器以 `Arc<DriverCache>` 共享缓存，克隆播放器不深拷贝世界。
缓存保存 post-step 状态，因此首帧时间之前保持首帧，不虚构未记录的初始世界；
只对两帧都存在且 generation 相同的刚体插值姿态/速度，出生、移除及槽位复用在
边界切换。`PlaybackSample::restore_boundary` 恢复完整边界 world，显示插值不写回
求解器状态。软体/拓扑等完整世界状态仍按边界应用，与实时物体的单向交互尚未完成。

---

## 17. Prism ECS/App 集成层 API（Layer 4）

### 17.1 默认极简（新手 5 行能跑）
```rust
app.add_plugins(PrismPhysicsPlugin::default());

commands.spawn((
    RigidBody::Dynamic,
    Collider::cuboid(1.0, 1.0, 1.0),
    Transform::from_xyz(0.0, 5.0, 0.0),
));
```

### 17.2 组件设计（Prism ECS 原生，可序列化）
- RigidBody { Dynamic | Kinematic | Static }
- Collider（内部指向共享几何资源 Handle<ColliderShape>）
- Mass / CenterOfMass / Inertia（可自动从 Collider 计算，也可覆盖）
- Velocity / AngularVelocity
- Friction / Restitution / PhysicsMaterial
- Joint 组件族（impl Component）
- CollisionLayers { memberships, filters }

### 17.3 事件与查询
- CollisionStarted / CollisionEnded / TriggerEvent（Prism ECS event/observer）
- SpatialQuery：raycast / shapecast / overlap / point_project，作为 ECS SystemParam 直接注入。
- Observer 驱动：接触即触发 observer，遵循 Prism ECS 生命周期与事件契约。

### 17.4 易用性加分项
- 单位自解释（SI），gravity 默认 -9.81。
- Debug 可视化插件：碰撞体线框、接触点、约束、休眠状态、Island 着色。
- 诊断面板接入 Prism Diagnostics：步耗时、活跃刚体数、接触对数、岛数。

---

## 18. 确定性与联机

当前状态：core 使用 f32 / glam，没有 `deterministic` feature 或定点/软浮点求解路径。
完整内存快照和同构建 world hash 已有；world hash 按 Debug schema 生成，并分配与世界
规模相关的临时内存，不是稳定磁盘/网络编码或每帧热路径方案。以下是尚需实现、跨平台
验证的设计要求，不能用固定遍历顺序或单机 replay 测试代替位一致性验收。

- feature deterministic：软浮点或定点数学，稳定排序，跨平台位一致。
- 快照/回滚 API 供 rollback netcode（GGPO 风格）使用。
- 与高性能 f32 路径二选一，编译期切换，零运行时代价。
- 状态哈希每帧校验，desync 自动检测定位。

---

## 19. 质量与可信度基础设施

- 确定性回归测试 + 模糊测试 (fuzzing)：随机场景跑 headless，检测 NaN/爆炸/desync。
- 黄金帧对比 (Golden replay)：缓存参考轨迹，CI 检测数值回归（借力离线序列化）。
- 能量/动量守恒监控：运行时断言物理量守恒，越界报警，调试玄学 bug 的杀手锏。
- 基准套件：堆叠、关节链、布料垂布、破碎、流体溃坝，持续跑性能看板。

---

## 20. 能力全景（分级）

```
Tier S (定义下一代身份，UE/Unity 没有):
  · 统一 XPBD 全物态双向耦合
  · MPM 沙/雪/泥/黏弹可塑
  · GPU-Driven 持久化管线（状态常驻显存, indirect dispatch, 零拷贝）

Tier A (研究前沿，工业化落地):
  · VBD / 投影动力学 多求解器插槽
  · 降阶软体（模态子空间）
  · 自适应子步 + 空间 LOD 物理
  · 实时 Voronoi 破碎 + SDF 世界表示
  · 异步流水线化仿真 + 状态插值
  · 动态刚体装配：复合体合并/拆分 + 可断关节 + 吸附对齐原语（究极手级构造, §24）
  · 刚体/多体气动：面元升阻+失速 + 推进反扭矩 + 浮力 + 空间风场/滑流（究极手级飞行, §25）
  · 降阶坐标铰接（Featherstone ABA）：极大质量比/长链零漂移、少子步稳定（§27）

Tier B (对标商用旗舰):
  · 关节马达 / 破坏 / 力场 / 毛发-绳束 / FLIP-APIC 流体
  · 角色布偶：swing-twist 椭圆锥限 + 软限位 + 关节伺服 drive（§26）
  · 布料拓扑级撕裂：顶点分裂生成裂口 + 裂纹前沿传播 + 穿刺（§28）
  · 确定性联机 rollback + 状态哈希校验
  · 时间倒流 / 慢放 / 局部时停
  · 约束 DSL + 参数热重载

Tier C (地基, 做到最好):
  · Island 并行 / 睡眠 / CCD / warm-start
  · 空间查询 (raycast/shapecast/overlap)
  · 调试可视化 (接触力/应力热图/收敛曲线)
  · 序列化 / 缓存 / 离线烘焙
  · 确定性回归 + 模糊测试 + Golden replay + 守恒监控
```

---

## 21. Crate 拆分与落地形态

```
pkg/
  prism_physics_core     // Layer 0-3: 无 ECS 宿主依赖的物理内核
  prism_physics_geometry // Layer 1: 几何、BVH、GJK/EPA、SDF
  prism_physics_gpu      // wgpu compute 后端与 resident runtime
  prism_physics_ecs      // Prism ECS/App 固定步同步桥
```

prism_physics_core 不依赖 Prism ECS（纯数据 + trait），保证可被服务器逻辑或其他宿主复用；prism_physics_ecs 只做同步桥接。当前真实 ECS 固定步顺序为 `Sync -> Step -> Writeback`。软体已有 `SoftBodyBinding -> PhysicsBindings -> SoftBodyHandle` 的创建、编辑替换、移除与代际映射，模拟状态由 `PhysicsWorld::soft_bodies` 所有，不再只是 core 存储插槽。

MPM 已通过 `MpmBinding -> MpmRuntime -> MpmParticleSnapshot` 接入同一固定步边界：authoring/backend/budget 变化会重建 runtime，固定步不匹配或 snapshot 失败不会发布伪造状态，preferred-GPU 会记录实际 GPU authority 或显式 CPU fallback。可选 `MpmSurfaceConfig` 按有界 CPU scalar-field / marching-tetrahedra 路径发布 `MpmSurfaceSnapshot`；节点、单元、采样访问及输出顶点/三角预算受限。`version` 表示来源粒子版本，`epoch` 表示 runtime 生命周期，`revision` 表示该 epoch 内的表面发布序号；只改表面配置也能从最新粒子快照重建，不要求先成功步进，因此以 `(epoch, revision)` 去重。关闭/无效配置清除旧 surface，空粒子快照发布空 mesh。

GPU 生产端另已提供 `MpmRuntime::with_gpu_context` 与 `publish_surface`：从宿主收养同一组 wgpu handles，以共享 adoption identity 校验设备/队列来源；直接从驻留粒子生成固定域 scalar field，经 Freudenthal 六面体分解、GPU exclusive scan 与 triangle-list emission 发布不可变 `ResidentSurface` lease。32-byte vertex、16-byte draw-indirect、4-byte status ABI 明确；发布不映射粒子、几何、数量或状态，不等待 CPU。非法粒子/输出溢出抑制整次 indirect draw，预算和设备上限在提交前校验，存活 lease 数受限；消费者必须持有 lease 至 GPU 完成。上传替换不重置发布序号或覆写旧 lease。当前采样遍历全部 node/particle 对，复杂度 O(nodes × particles)，工作预算只限制成本、不代表大规模性能达标。7 项定向测试（其中 4 项真实 GPU）通过，不等于 ECS/渲染消费、动态域、全部求解器或端到端零拷贝已验收。

ECS 已接入 `MpmGpuHost`、`MpmResidentSurfaceConfig` 与 `MpmResidentSurfaceSnapshot`。GPU backend 的 `resident_only` 路径在未要求 CPU 表面时不生成粒子 CPU snapshot；CPU fallback、显式 readback 或 CPU 表面需求仍发布 portable 输出。模拟来源 `(epoch, version, tick)` 与表面 `revision` 分开计数，配置修改或 lease 容量恢复可重试同一来源，不虚增模拟步。host 身份、backend、步预算或初始 solver 修改会退休旧 epoch；表面配置修改保留运行态。发布前后检查 authoring，覆盖 insertion observer 原地修改及后发布实体修改先发布实体的情况，不遗留不同 epoch/config 的 native、portable 或 runtime 缓存输出。旧 consumer lease 不因 ECS 移除而失效，非法含 NaN 的表面配置也不误删有效粒子来源。15 项定向回归（其中 11 项真实 GPU）通过；该生命周期接线不等于渲染提交/完成 fence、真实画面或规模性能已验收。

可选 `prism_render_app` 的 `physics` feature 已提供 `PhysicsSurfacePlugin`：`MpmSurfaceSnapshot.mesh: Arc<SurfaceMesh>` 经原生 `Mesh` / `Assets<Mesh>`、render-asset extraction 与 `RenderMesh` preparation 更新 vertex/index GPU buffer，再由 `SceneRegistry` geometry、可见性 instance、网格/材质绑定进入 native draw queue。新增发布会把 CPU 几何复制进原生 Mesh；未变化帧只克隆 snapshot 的 Arc，**不是 GPU resident 零拷贝**。物理代理走普通的按视图可见性提取；render app 会为每个 `(camera, output, viewport)` 使用局部 target，并在统一帧图中稳定合成到输出。零视图不会虚构绘制工作；某个输出容不下相机视口时只拒绝该相机/输出组合，不合并摄像机，也不清除其他生产者的工作。禁用、移除、空/非法网格的资源卸载、失败重试与原生 geometry revision 生命周期已有处理；本轮多视图图准入/异常路径与物理 surface 生命周期分别有定向回归，但尚无 MPM 双摄像机真机画面集成测试，更不代表物理 GPU parity 或真机画面/性能验收。GPU resident 零拷贝、场景 Demo、广泛真机 GPU 覆盖与匹配硬件性能证据仍未完成。

---

## 22. 路线图

| 阶段 | 目标 | 交付 | 状态 |
|---|---|---|---|
| M0 | 数学地基、SoA、BVH broad-phase、扩展点预留 | 基准可测 | ✅ 完成 |
| M1 | XPBD 刚体 MVP + 球/盒/胶囊 + 接触摩擦 + 子步 | 能堆箱子稳定 | ✅ 完成 |
| M2 | 关节族 + 空间查询 + 事件/Observer | 可做门/车/机关 | ✅ 完成 |
| M2.5 | 异步流水线 + 状态哈希（联机地基） | 插值无抖动 | ✅ 完成 |
| M3 | Island 并行 + 睡眠 + warm-start + rotational conservative-advancement CCD：shape-cast + 位姿回绕 | 万级刚体 60fps | 🟡 睡眠已达预算（mean 24.925→0.37 ms，P99 0.35–0.62 ms，0/600 帧超 16.667 ms）；全醒 median P50 由 40.727 降到 16.76 ms，但 P99 在 19.4–36.8 ms 之间随机器负载大幅漂移，**未**全部进入稳定帧预算。`sample` 证据显示窄相位串行段已从 49% 降到 24.6% busy，剩余瓶颈是岛求解关键路径与调度等待，见 §22.2；release 模式复核（2026-12-31，bench profile）：全醒 CPU P50 **15.087 ms**（mean 16.419、P95 25.718、P99 35.788，48/180 帧超预算）、全睡 P50 **0.372 ms**（P99 0.584，0/180 超预算）；GPU resident release 全醒 P50 16.286 / P95 18.446 / P99 49.072，静止 5.538 / P99 16.739。故「P50 进预算」在 release 下成立，**稳定 60 fps 仍不成立**；尚无匹配硬件矩阵，不由算法存在推导与 UE/Chaos 整体对等 |
| M4 | 布料 / 软体 / 绳索（统一约束复用） | 交互式布料 | ✅ 完成 |
| M4.5 | 离线烘焙 + Golden replay CI | 缓存回放 demo | 🟡 bounded Offline/Playback、完整内存快照、可变帧长刚体显示插值播放器和软体轨迹磁盘 CRC 已有；全世界磁盘资产、Bake/热重载/流式集成、实时单向交互及完整场景验收仍缺，见 §16 |
| M5 | GPU 后端（流体/大布料/破碎） | 十万粒子 | 🟡 kernel 与独立 parity 测试已实现；MPM 已有统一 runtime、ECS 粒子 snapshot 与 CPU copy 原生渲染桥，其他求解器跨层回写、广泛真机覆盖和性能证据仍缺失 |
| M5.5 | MPM（沙/雪/泥）+ FLIP/APIC 流体 + 表面重建 | 溃坝/沙堆 demo | 🟡 CPU/GPU MPM stage、resident runtime、ECS 固定步粒子快照、预算受限的 CPU 表面重建、版本化 surface snapshot、原生 Mesh/render-world extraction/GPU buffer/draw queue 桥、按 `(camera, output, viewport)` 的局部 surface target 与统一帧图合成、以及公共 GPU fluid step 的 APIC 路由已实现；渲染桥有两条路径且都在 main：CPU copy 的 `PhysicsSurface`，以及**零拷贝**的 `PhysicsResidentSurface`（`pkg/prism_render_app/src/physics_surface/resident.rs`，配合 `MpmResidentSurfaceConfig::resident_only` 与关闭 CPU 重建的 GPU `MpmBinding`；与 physics 共享**同一个** renderer host adoption，独立获取/采纳的设备被 typed 拒绝；队列必须把 `ResidentDrawRequest::lease` 挂进 external-indirect sidecar、每个 graph 重新导入物理参数缓冲并 `retain_external_owner`，未确认完成时保留租约而不是假定 present 是 fence——`request_lease` 语义只在单 surface pass 内成立，自定义 draw override/split-response 合成是显式拒绝）。仍缺：MPM 双摄像机真机画面集成、场景 Demo、广泛真机 GPU 覆盖与 P50/P95/P99 验收，以及 cloth / fluid / resident 刚体与 MPM 同等级的零拷贝回写（今天只有 MPM 三角形流这一条） |
| M7 | VBD / 降阶软体 + 自适应 LOD | 巨型软体实时 | ✅ 完成 |
| M8 | 约束 DSL + 参数热重载 | 编辑器实时调参 | ✅ 完成 |
| M9 | GPU-Driven 持久化管线 + 实时 Voronoi 破碎 | 零拷贝 + 动态裂纹 | 🟡 **刚体侧 GPU resident 管线已落地**（`prism_physics_gpu::rigid::resident`：body 状态只上传一次，之后积分/姿态/AABB/LBVH refit 全在设备；每阶段工作计数由设备生成并经一个 16 B indirect 块派发；pair 槽位帧稳定以复用 warm start；确定性 Jacobi TGS-soft 求解；能力溢出与不支持的对类型**fail-closed** 锁存为 typed failure 而不是半步世界；步进路径零 host sync，240/200 帧断言 `host_sync_count() == 0`）。宽相 motion gate（2026-12-29）：`motion_probe` 在求解结束后记录是否有任何一个 body 的位姿离开 `capture_frame_pose` 存的帧起点（睡眠计时器 `pos.w` 故意排除，睡眠体会走计时器而不动），下一帧 `build_motion_args` 把该标志变成 **零 workgroup** 的 indirect 派发，于是 `broadphase_count/fill` 不执行、`COUNTER_PAIRS` 保持 0、`build_args` 把后续 narrow/warm/incidence/求解全部缩到 0；首帧由构造期把标志播为 1 保证开局建对集；gate 只会「过度开启」（任一位姿变化，包括小于 1 ULP 的旋转，都会重新打开），因此不会漏接触。10k 实测（M2、含设备 poll 的完整帧）：静止网格 mean 18.116 / P50 17.170 / P95 20.896 / P99 32.194 ms（`skipped==1`，比 gate 前的 mean 27.213 / P50 24.590 快 33%），全醒网格 mean 26.423 / P50 25.987 / P95 30.250 / P99 37.380 ms（gate 未置位，与争用噪声内一致）——仍**比 CPU 慢**（全醒 P50 16.76 ms），残留成本是每帧必跑的固定 pass 与每 pass 一次派发的开销，不是宽相遍历。按叶 partial-prune（只重走受影响子树）**明确不做**：它必须保留上一帧 pair 集并对新增 pair 去重，会破坏「pair 槽位帧稳定 → warm start 靠槽位继承」契约，代价大于收益。600 步 CPU parity：6 球网格逐位一致，5 体柱最差 0.0187 m 且按 `layers * REST_SLOP + POSITION_TOLERANCE` 解释为 Jacobi 与 Gauss-Seidel 每层一个接触 slop 的差。**box manifold 已落地**（2026-12-29：`narrow_phase` 新增 analytic box/box、sphere/box、box/halfspace 流形——SAT 面/边判别后把入射面用 Sutherland-Hodgman 对参考面裁剪、最多 4 点、点序 deepest-first 且 `(pair,point,side)` 打包身份不变；不新增任何 host 数据通路，`host_sync_count()` 仍为 0。400–1200 步与 crate 内 CPU 流形孪生逐体 parity：box 网格 垂直 ≤0.12 mm、横向 friction creep ≤10.4 mm；两盒叠堆 垂直 ≤1.15 mm、横向 ≤9.6 mm、速度 ≤5.8 mm/s（Jacobi gather 与顺序 sweep 在双接触耦合下的固有差，按实测记录而非放宽容差）；球压静态盒 垂直 5.96e-8 m。静止盒网格的 `skipped==1` motion gate 仍成立）。**接触求解欠松弛修正（2026-12-29，`bd3d6a7646`）**：`solve_pair` 原本是对共享速度快照的 Jacobi 投影，而 `gather_apply` 会把一对里所有点的冲量加到同一刚体上，于是带 `n` 个接触点的刚体一次迭代拿到的是所需的 `n` 倍——迭代增益 `n·mass_scale` 不是压缩映射，累积量在 0 与 `n` 倍平衡值之间振铃；yawed 盒四角 ULP 级的深度差被逐帧放大成自旋与侧向蠕动，而轴对齐盒因四角算术精确相消把缺陷掩盖了。修法：`incident_points(i)` 读既有 `body_counts` 前缀和得到每个刚体的接触点数，`jacobi_relaxation(i,j) = 1 / max(incident(a), incident(b))` **只**乘在 soft/biased 的 `solve_pair` 上，硬清理 pass 不乘（两者都乘会让偏置恢复速度残留，静止高度变成 0.67 mm 极限环）；box/halfspace 的四角排序加入 `1e-5 * max(half extent)` 的 tie-break，近似等深的角保持枚举序，warm start 仍贴同一角。实测（600 帧）：yawed 盒从侧向 14 mm 蠕动 + 抬高 5 mm + 0.03–0.25 rad/s 永久自旋变为 `(1.4e-10, 0.4947233, 2.7e-10)`、`|w| = 0`、与 CPU 孪生垂直误差 0.000000；yawed 底箱 + 上箱从数十米爆飞变为 `(9e-10, 0.4945714, -7e-10)` / `(3.6e-9, 1.4891764, -3.2e-9)`、零角速度、5.4 mm slop 穿透。代价（10k、M2、含设备 poll）：静止 mean 18.131 / P50 17.575 / P95 19.672 / P99 21.445 ms，全醒 mean 26.969 / P50 26.955 / P95 28.757 / P99 32.689 ms（全醒 P99 由 37.380 降到 32.689）。两条已实测并回退的死路：把 `inv_mass / n` 塞进 `effective_inverse_mass` 会因 `- impulse_scale * impulse` 阻尼项不随质量缩放而把软增益抬高 `n²` 倍（垂直通道冲到 1e14）；只欠松弛法向、不松弛阻尼项比原缺陷更差（堆叠速度误差 0.169 m/s）。另注意 `read_bodies()` 返回的是子步中段快照（重力已折入待推进的子步），故速度车道天然带一个子步的自由落体偏移（0.041 m/s），位置车道才是判据。**capsule 流形已落地**（2026-12-29，`df89978405`/`050a0a966b`）：`ResidentShape::Capsule { a, b, radius }` 用**刚体局部**段端点 + 半径，`shape`（a, radius）与新增 `shape_ext`（b）两条 vec4 lane 承载，body 记录 160→176 B；惯性沿用 core 的胶囊解析式（圆柱 `k=2h` + 球 `r`，`I_axis = ½m_c r² + 0.4 m_s r²`、`I_perp = m_c(k²/12 + r²/4) + 0.4 m_s r² + m_s h²`，按段方向投影到对角），段相对质心偏移会被 `InvalidInput` 拒绝而不是静默重定心。窄相位新增段最近点、限幅段/段（Ericson）、段/盒的顶点行走距离与段对参考面的两点裁剪；约定仍为 `b→a` 法线、≤4 点、deepest-first 且 `1e-5·extent` tie-break、`sep = -depth`，warm start 点身份不变；`validate_scene` 现在除 two halfspace 外全支持，4×4 支持矩阵有穷举单测，`resident_rigid_smoke` 的 typed 拒绝改成断言精确的 `UnsupportedPair { a: "halfspace", b: "halfspace" }`。与 CPU 孪生（`rigid/resident/capsule_twin.rs`，覆盖全部 16 种组合）400–1200 步 parity：倾斜胶囊落 halfspace 垂直 2.06 µm / 横向 1.88 mm、胶囊落盒垂直 0.633 mm / 横向 25 µm、胶囊叠堆垂直 0.178 mm / 横向 85 µm、球压胶囊摇篮垂直 6.03 mm（每个球同时压两条轨，`jacobi_relaxation = 1/max(incident)` 在设备侧把软 pass 欠松弛 1/2 而 CPU 参考是顺序 sweep，楔形又放大约 2.6 倍法向载荷；单接触场景两侧因子都是 1，可到微米级）；同一场景两次运行逐位相同、`host_sync_count() == 0`、静止胶囊网格的 motion gate 在第 34 步关闭。代价：球只用场景的 P50 中位数 17.852 ms（改动前 17.693，+0.9%）、全醒 P50 中位数 29.996 ms（改动前 30.047，−0.2%），设备占用 +320 KB（139 189 436 B）。release 基准已补（2026-12-31，bench profile，同一 1 万刚体场）：全醒 mean 17.092 / P50 16.286 / P95 18.446 / P99 49.072 ms，静止（motion gate 生效）mean 5.829 / P50 5.538 / P95 9.816 / P99 16.739 ms；对照 CPU XPBD release 全醒 P50 15.087 / P95 25.718 / P99 35.788、全睡 P50 0.372 ms——GPU 的 P95 更紧、P50 略慢、睡眠路径因每帧固定派发而明显落后。resident 关节已落地（2026-12-31）：`ResidentJoint::{Ball, Revolute}` + `ResidentJointMotor { target_velocity, max_effort }` 在构造时随场景一起授权（`ResidentWorldConfig::joint_capacity` 默认 0，等价于没有关节阶段、世界布局逐字节不变；`validate_scene_with_joints` / `new_with_joints` / `read_joints`，五类 typed 拒绝：容量超限、body 索引越界、两端都是静态体、退化轴、非有限 anchor/限位/effort）；`GpuJoint` 144 B、`GpuJointImpulse` 32 B 由布局测试钉住。求解器里关节是**与接触并列的第二套行**：球铰 3 条点行，转动副再加 2 条铰链行（铰链基由实时位姿导出、角度按构造时的 `rest_a`/`rest_b` 计量），per-body 关节行表用与接触相同的 count → scan → fill 建成升序 `(joint, row)`，并在子步循环内**夹在接触的 `gather_apply` 之间**派发，于是接触与关节在一轮迭代里互相可见（行集之间是块 Gauss-Seidel、行集内部是 Jacobi），warm start 按稳定的 joint 槽位继承。关节的速度求解**故意不带 Baumgarte bias**（与 `solve_pair` 不同）：带 bias 的累积量会在每个子步把该 bias 当动量重新注入；限位是速度级单侧约束 + 位置级修正，马达按 `max_effort * substep` 截断且不累积。parity（对 host 孪生，逐体分布）：3 节球铰链 600 步最差 3.13e-6 m / 3.96e-5 m/s；1:1000 质量比 16 子步 × 8 迭代 6.27e-6 m / 4.51e-4 m/s（anchor 分离 1.3 mm）；转动副单摆 600 步 2.91e-4 m / 1.37e-3 m/s（前 60 步 1.1e-6 / 8.1e-6，长程分歧来自 `atan2` 在混沌摆上的放大，测试分两个窗口分别断言）；两次 400 步运行按 `f32::to_bits` 逐位相同。限位对 −0.2 rad 停在 −0.2085（不越过 0.02 容差）、马达在目标 2.0 rad/s 下稳到 2.0012、`0.02 N·m` 上限下只有 0.2971；5 rad/s 撞限位时能量 4.33333 → 峰值 4.33333、停死不回弹。代价（10001 体 / 2000 关节：1800 球铰 + 200 带限位马达的转动副，争用机器 load 18–30，绝对值按模块文档约 2.5 倍偏大，只有比值可报）：静止 2000 关节 mean 30.7 / P50 29.7 / P95 37.3 / P99 47.4 ms 对无关节 25.5 / 21.9 / 51.6 / 75.5（+35%）；全醒 54.7 / 53.2 / 73.5 / 87.5 对 45.5 / 41.7 / 73.6 / 93.9（+28%）；关节阶段 2026-12-31 纳入 motion gate（`resident_rigid_joint_args.wgsl` 复用宽相的 `COUNTER_MOVED`，在 `reset_scratch` 清标志前建 indirect 块，12 次关节派发全部改 `dispatch_workgroups_indirect`：block 0 按 joint 槽位、block 1 按 body **容量**（因为行表在 `body_count` 处的哨兵槽也给 `joint_clear` 填）、之后每个 joint-row scan 级一个 block；`ResidentMetrics::joint_workgroups` 暴露三个计数使 gate 可审计而不必 stall）。实测（1601 体 / 1560 关节，120 帧）：静止带关节 mean 38.263 / P50 35.127 / P95 58.336 ms，无关节 24.639 / 23.169 / 29.634 ms；被 gate 的帧 `joint_workgroups == [0,0,0]`（连续 30 帧断言）说明**设备**工作确实省掉了，残留的 10–14 ms 是 host 侧记录 12 个零尺寸 indirect pass 的成本，不回读标志就无法消除；`wake_body()`（清 ASLEEP、写速度、置 moved 标志）在同一帧恢复完整关节求解（`skipped == 0`、`joint_workgroups` 三项非零）——只写速度不够，`sleep_update` 会把它清掉。restitution 迭代数已可配（`ResidentWorldConfig::restitution_iterations`，默认 1，与之前逐位相同；每轮独立 gather，因为该 pass 从实时速度重算）：实测 e=0.8 时球 5.5590→4.2837 m/s（e_measured 0.7706）、平板盒 4.4145→3.3681（0.7630）、两盒堆叠 2.6160→0.1004（0.0384），而 1/2/4 轮**逐位相同**——四点的盒流形（四个 154.33 N·s 等冲量）没有像我预期的那样过冲，与 0.8 的差是帧量化而非未收敛，所以这个开关目前**没有被证明能买到任何东西**。关节行表规模修了一个真实缺陷（`6d937e9db4`）：`joint_row_fill` 按「每个可动 incident body」写 `MAX_ROWS`(8) 行（一个关节两侧各写一次），但表按 `joint_slots * JOINT_ROWS` 分配，于是两个可动体之间的关节需要 16 槽却只有 8 槽，`if (at < params.counts.z)` 与 per-body 排序静默丢掉第二个 body 的行——布偶用满 `joint_capacity` 时**每个关节都少一侧约束**，而 3 关节链因为容量有余（40/64 行）一直精确，这就是「链条正常、人形散架」的真因；此前「warm start 每个子步重放导致冲量翻倍」的读数只是行被截断后无人抵消累积量的后果。配套 `9426f13fdc` 把 joint relax pass 改成 1.0（与接触 relax 一致）：接触累积量经 `max(x+raw,0)` 可以一步撤销，关节行只会 `+= delta*relax`，所以重放的种子只能靠最后一轮满纠正收回尾巴。accumulator 契约已写进 `# Joints`：持久值是**每个子步的总量**（1 kg 悬挂链在 1/4/16 子步下为 0.177 / 0.044 / 0.011 N·s，对应 `m·g·dt/S`），每子步由迭代重推、每子步重放一次，不存在「帧总量 vs 子步量」两个量，故没有加第二个缓冲。布偶证据（16 体 / 15 关节：3 球铰脊柱、2 球铰肩、2 转动副肘、2 球铰腕、2 球铰髋、2 转动副膝、2 转动副踝，从 5 cm 落下 600 帧，默认 4 子步）：能量代理峰值 38173 / 4329 / 792 → **10122 / 9.8 / 2.5**，最差关节分离 **5.193 → 0.130 m**、最差位移 5.932 → 1.595 m、末速 0.694 → 0.154 m/s；两次运行 `f32::to_bits` 逐位相同、600 帧 `host_sync_count() == 0`；`a_dropped_humanoid_holds_together` 已取消 ignore 并以**原阈值**通过（0.25 m anchor、3 m 位移）。子步单调性也从「越算越炸」变成「越算子步越准」：分离 0.22 → 0.13 → 0.01 m（1/4/8 子步），速度稳定在 3.61/5.73/5.44 m/s，不再 7.23 → 17.33 → 34.78。髋以上行被截断时 4 体脊柱链单测 19.39 m/s / 8.95 m 拉伸，修复后 4.25 m/s / 0.00 m。关节 parity 同向改善（同一适配器、同机复测）：3 节球铰链 600 步 3.24e-6 → **1.86e-6 m / 2.59e-5 m/s**；1:1000 质量比 9.72e-6 → **4.05e-6 / 2.27e-4**（anchor 分离 0.0013 → 0.0011 m）；转动副单摆 fanout 1 故与改动无关、数值逐位不变。明确边界：只能构造时授权（无运行时加/删，布偶增删要重建世界或预留容量）、球铰锥角同时约束 swing 与 twist、1:1000 质量比需要 ≥16 子步（默认 4 子步实测漂移 22.7 m）、没有关节摩擦/阻尼/断裂/PD 或位置马达/distance/fixed/prismatic、anchor 不对齐不会在验证时被拒绝而是第一个子步被拉到一起（有速度尖峰）。关节感知的休眠与唤醒已落地（2026-12-31，`4bffeb6ed8`/`205c220714`/`34e1104671`）：睡眠是**岛（island）属性**，岛 = 一个关节连通分量，host 侧对不可变关节表做 union-find，设备侧新增 `resident_rigid_articulation.wgsl`（计时、晋升、唤醒三趟）。判据不是「body 自身速度」而是**关节残差**：对每个 incident 关节比较该体锚点速度 `v + ω×r` 与对面体锚点速度，无 incident 关节的体仍用原来的绝对阈值，因此无关节场景逐位不变；晋升是**岛级原子**的——只有全岛每个动态体都安静超过 `sleep_time` 且全岛平均速度低于阈值才睡（防「下落/被携带的岛因相对速度为零而睡」）。强制不变量：**一条关节行永不连接「醒着的动态体」与「睡着的体」**，`wake_apply` 之后每个岛要么全醒要么全睡，这正是 gated 帧（复用上帧 pair 集、不派发任何关节行）成立的前提。唤醒：`articulation_wake` 在 `wake_apply` 之前跑，接触唤醒与 poke 都同帧跨关节传播、按构造没有跳数上限——3 链（间距 1.05 m、无接触通路）poke 端点后 **1 个 step** 全醒（两跳）、4×4 全关节格 poke 一角 **1 个 step** 后 16 个体全醒（六跳）、`chain(4)` 240 帧逐体读取从未出现混合岛。实测：16 体人形默认阈值（0.05 / 0.05 / 0.5 s）下首次全睡在第 **2168** 帧、该帧残余 **0 m/s**、能量代理 0、最差 anchor 分离 0.0032 m、2400 帧里 **0 个混合帧**，f2223–f2399 保持睡眠且 comet/anchor 残差/姿态漂移全为 0；静置的带关节世界 `skipped == 1`、`joint_workgroups == [0,0,0]`、`host_sync_count() == 0`。仍存在的限制：入睡要 **2168 帧（36.1 s 仿真时间）**，这是关节求解器极限环衰减慢（4 子步 / 4 速度迭代 / `1/fanout` 放松）而不是休眠调参问题；岛级休眠是**全有或全无**，一条抖动的肢体能拖住全部 16 体；守卫有一个已记录缺口——全岛相对速度安静、平均线速度为零、但整体绕自身质心自旋的自由漂浮岛仍可入睡（travel 守卫只有线性项，补它需要「本帧被支撑」位）。此前「带关节的布偶没有静止态（600 帧 0/16 睡眠、残余 0.154 m/s）」的问题已由上述岛级判据解决；关节阻尼仍按设计没有加。硬着陆瞬态（能量代理峰值 1.0e4 后衰减，8 子步可把 anchor 收到 0.01 m，4 子步适合静置不适合高速冲击）、被 gate 的带关节帧仍有约 13 个零尺寸派发的记录开销。运行时关节增删已落地（2026-12-31，`d1007a629f`）：句柄是 `ResidentJointHandle { slot, generation, world }`，`slot` 越界或跨世界 → `JointHandleUnknown`、已释放/复用 → `JointHandleReleased`（generation 是 u32，某槽位卸载 2³² 次后回绕）；`joint_handle(slot)` 把构造期关节转成可移除句柄。空闲表是 `joint_capacity` 上的 **LIFO**，所以槽位复用确定；派发范围 `joint_extent()` 是 `1 + max live slot`（加时扩张、删时从顶部收缩）——和刚修的行表缺陷同一个陷阱：派发与行表跟随**表**而不是 live 数量。退休槽位打 `JOINT_KIND_DEAD`，每个 pass（`row_count`/`joint_row_count`/`joint_row_fill`/`joint_warm_start`/`joint_solve`/`joint_relax`/`joint_project`）都在碰计数器前返回，尤其不得抬高 `joint_fanout`（它会除进同一 body 上**活**关节的 relax 因子）。连通性在**变更时**用 host union-find（path halving、smaller-root-wins）重烘，四次上传并重新发布 `island_count`/`joint_count`/extent，四个 articulation buffer 改成按容量分配，使 bind group 跨变更存活。休眠语义：**加**关节唤醒整个合并后的岛（moved 标志**和** quiet timer 归零——只清 timer 不够，`articulation_tick` 会把 timer 饱和在 `sleep_time`，满计时器的体下一帧会被重新晋升，这是真实测试失败暴露的）；**删**关节不唤醒任何体（同质集合的子集仍同质），重烘会丢掉陈旧关联。变更没有部分写入：拒绝时空闲表、generation 表、设备表与 articulation 表一个字节都不动。代价：`add_joint` 恰好**一次** body 回读（锚点/铰链轴要对活姿态测量，还要 `inverse_mass` 判静态对），计入 `host_sync_count()`；`remove_joint` 零回读；步进路径仍是零（变更前 0、add 后 1、30 帧后仍 1、remove 后 30 帧仍 1）。关节阻尼（`ResidentJointDamping`，`f32`，N·m·s/rad，默认 `ZERO`；`set_joint_damping(handle, …)` 只做 4 字节上传）存在 `GpuJoint::limit.w`，每个子步在 `joint_warm_start` 的第 7 行施加（0–2 是点块、3–4 铰链基、5 限位取消、6 马达，7 是唯一空闲行）：`W = 1/(t·(I_a⁻¹+I_b⁻¹)t)`、`q̇_new = q̇·W/(W + h·c) = q̇/(1 + h·c·W)`，对任意 `c ≥ 0` 都落在 `(0,1]·q̇`；转动副用铰链轴 `t`，球铰对三个世界轴分别阻尼（球体上精确）。**故意不阻尼点行**：那会软化 anchor 让姿态受载下垂，而阻尼自由转动不可能把 anchor 拉开（下表 anchor 列独立佐证）。core 只阻尼标量坐标（`Spherical` 是 `UnsupportedFamily`），所以全员球铰的布偶无法靠照抄 core 实现，这里做了推广并在文档里说明。布偶实测（16 体、`LIMIT = 4000`，ignored 测试 `measure_joint_damping_against_sleep_latency`）：`c = 0` 入睡 **2168** 帧、残差 0 m/s、anchor 0.7 mm；`0.25` **376** 帧（0 m/s、0.2 mm、姿态相对 c=0 移 7.5 cm）；`0.5` **472** 帧（0 m/s、0.6 mm、7.1 cm）；`1` 与 `2`、`8` 在 4000 帧内**永不入睡**（残余 0.11/0.051/0.081 m/s、自旋 0.459/0.316/0.434 rad/s）——即阻尼把入睡缩短 4.6–5.8 倍但**只在窗口内**，`c ≥ 1` 会喂出一个 0.32–0.46 rad/s 的慢速蠕动极限环，永远压不到 0.05 rad/s 的休眠阈值。默认仍是 0.0，我不替使用者选值。逐位证据：半空间 + 4 球铰链 60 帧的 golden FNV-1a 是 `0x3685_843b_8886_4e47`，改前 shader 采集、新 kernel 在 `c = 0` 逐字节复现，另有「隐式 ZERO 与显式 `set_joint_damping(ZERO)` 逐帧相等」测试。一处诚实更正：模块原先写首次入睡 1894 帧，`c = 0` 实测两次都是 **2168**（36.1 s），且该 trace 与 `HEAD` 逐位相同，故 1894 是旧值，文档与 ignored 测试的提示已改成 2168（`1500..=2200` 窗口与其他阈值未动）。 同批复核（变换发布）：`prism_physics_gpu --lib` **1095 通过**（1088 + 7 个新单测）、`resident_rigid_instance_publish` **7 passed / 1 ignored**（ignored 是 10k 成本测量），其余 resident 目标与上文数字一致（smoke 5、validation 18、parity 2、box_manifold 6、box_stability 2、capsule 6、joint_parity 7、joint_motion 3+1、restitution 1+1、ragdoll 2+3、joint_sleep 4、joint_runtime 8、joint_damping 10）；本轮 `terrain_contact_parity` 也通过（它此前由另一会话未跟踪的地形改动造成失败，与本切片无关）。body 的运行时增删已落地（2026-12-31，`1daf73d653` + `1c290ffffe`）：`ResidentWorldConfig::body_capacity: Option<u32>`（`None` 即授权数量，既有使用者逐字节不变）、`ResidentBodyHandle { slot, generation, world }`（与关节句柄同形）、`add_body`/`remove_body`/`body_handle(slot)`/`body_capacity()`/`body_count()`（live）；typed 失败 `BodyHandleUnknown{slot}`/`BodyHandleReleased{slot,generation}`/`BodyCapacityExceeded{bodies,capacity}`，每次拒绝都在第一次写入之前返回。退休槽位打 `SHAPE_RETIRED = 4`（非动态、`update_aabb` 给反转盒、被 `owner_pairs`/`gather_neighbors`/`publish_instances` 跳过、`ISLAND_NONE`），**`remove_body` 的策略是「杀掉全部 incident 关节」**（不是拒绝到调用方先解绑；理由写在 rustdoc：拒绝会让删除永远无法独立完成，而被杀的关节句柄随后报 `JointHandleReleased`）。代价：每个备用槽 **484 设备字节**（176 body + 176 回读 lane + 96 per-body scratch + 36 层级叶）与 208 host 字节，由 `a_body_slot_costs_the_documented_memory` 断言；`add_body` 上传 176 B 体位姿 + 计数 + 一次 submit（`update_aabb`/`clear_bounds`/`build_bounds` + articulation 重烘），**0 host sync、0 分配、不重建 bind group**；`remove_body` 同量外加退休 lane 与每个被杀关节 64 B 冲量清零，同样 **0 sync**；未用容量时每帧成本为 0（备用槽只加宽 `body_stride`，`reset_scratch` 的 extent 在默认容量下等于旧的 `count+1`，且带备用容量的静止世界仍报 `skipped == 1`）。9 个测试覆盖：槽位内存、未用容量零成本、加体只唤醒它接触的岛（20 m 外的堆逐位不变且继续睡）、删支撑后堆落下、删带关节的体后 60 帧内 `read_contacts` 从不出现退休槽且 `read_joints` 清空、容量耗尽/陈旧与跨世界句柄拒绝且世界逐位不变、同一 add/remove 脚本两次运行 `f32::to_bits` 逐位相同（300 步）、变更零 sync。必须说明的边界：容量**构造后固定**（bind group、叶集合与三个 scan 金字塔都按它开缓冲，增长=重建世界，故生成器要预留）；删除必然连带关节；删除唤醒是 **host 侧 0.05 m 余量的 AABB 探针**而不是接触图遍历（只直接唤醒碰到的邻居，更高的第三层由窄相位在该邻居移动后唤醒——不要声称「host 会唤醒整叠」）；新增体不是睡着而是正常积分（motion gate 会被它打开一帧，静止后重新关闭）；`pair_capacity`/`incidence_capacity` 默认值现在按**槽位**数推导（预留容量同时预留 16 对/体的对上内存）；`read_bodies()` 返回 `body_extent` 项，退休槽报告原点而不是陈旧位姿。活关节仍不能 retarget（改 anchor/轴/限位 = 先 remove 再 add）。**未完成**：GPU 侧动态破碎与碎片的渲染发布（CPU consumer 已落地，见 §13.1）、body 的运行时增删与活关节 retarget，以及 **resident 刚体 / cloth / fluid 的零拷贝渲染回写**\n\n**物理侧的变换发布已落地**（2026-12-31，`e10e92f573` + `bb37ce7313`）：`ResidentInstanceRow::from_pose` 按 render 的 `GpuSceneTransform { rows: [[f32; 4]; 3] }`（48 B、row-major 仿射 3×4，`pkg/prism_render_architecture/src/gpu_scene/upload.rs:44`）写出 `[[m.x_axis.x, m.y_axis.x, m.z_axis.x, t.x], …]`，行序由 `pkg/prism_render_app/src/visibility/lower.rs:8-21` 的 `scene_transform` 与消费端 `shadow_depth.wesl:60` 的 `transpose(mat4x4(affine[0], affine[1], affine[2], (0,0,0,1)))` 双向佐证，并用 identity／纯平移／绕 Y 90° 三个手算矩阵 + 48 B 尺寸 + 旋转体回读钉住。映射用 `author_instance_rows(&[ResidentInstanceMapping { body, scene_row }])` **整表替换**、`clear_instance_rows()` 清空；写入前拒绝「同一 body 映射两次」与「两个 body 共用一个 row」（后者是设备侧写竞争而不是取值问题），拒绝时保留原映射；未映射体带 `INSTANCE_ROW_NONE = u32::MAX` 被 shader 跳过，故其行保留 render 最后写入的内容。每帧一次派发、零回读，`instance_capacity: 0`（默认）零字节零派发且场景逐位不变；10k 存储 520,020 B（10,000×48 B 行 + 10,001×4 B 映射 + 16 B 参数），回读 staging 惰性分配。成本只给界：每帧 1.76 MB 位姿读 + 480 KB 行写、157 个工作组 ≈ 20 µs @100 GB/s——争用机器上 run-to-run 抖动 97 ms，任何「映射 vs 未映射」的差值都在噪声里，故不写假数。render 侧要做的只剩：把 `instance_buffer()` 绑到 `scene_current_transforms` 那个 read-only storage 位置（`opaque.wesl:67`、`visibility.wesl:10`、`shadow_depth.wesl`、`shading_resolve.wesl:477`、`ssr_prepass.wesl:79` 已这样声明，无需拷贝或额外 usage）、停止对已映射行逐实例上传、保持实例序等于 `scene_row`、处理 device generation；`previous_transforms` 若要历史得自己 `copy_buffer_to_buffer`（本表就地覆写）。无局部缩放是真实缺口（body 没有 scale），不是妥协。

零拷贝上屏的**具体阻塞点**（本轮勘察结论，供后续执行）：render 侧的实例变换是 `pkg/prism_render_architecture/src/gpu_scene/upload.rs` 里的 `GpuSceneTransform { rows: [[f32; 4]; 3] }`（48 B 仿射行表），现在只由 CPU 稀疏上传（`pkg/prism_render_app/src/native_scene_gpu.rs` 的 `current_transforms` / `previous_transforms`）。要做到刚体零拷贝，需要三件事同时改动：(1) render 暴露 transform 表 buffer 并允许外部写（含 device generation 校验，避免跨设备复用）；(2) physics 增加 body → scene row 的映射与一个 publish pass（一帧一次、48 B/体、零回读），(3) `previous_transforms` 与 current 表保持一致，否则 temporal reprojection 会读到不连续的上一帧姿态。三者跨两个 crate，且 `pkg/prism_render_app` 正被另一路工作改写，故本轮只把契约与阻塞点写清楚，不动代码。capsule/box 的两点裁剪在段平行或完全内嵌时退化为单最深点（不做第二点，避免引入不稳定角点） |
| M10 | 动态装配：力累加器/施力 API + 通用可断关节 + 装配图/复合体合并·拆分 + 吸附几何原语 + GrabDrive | 实时搭建 200+ 零件载具 60fps、焊点可断、抓取不穿墙 | 🟡 core 装配/施力、ECS 显式 assembly 请求及普通 `RigidBody` authoring 的合并拆分、完整成员坐标系/速度/偏心力映射和力驱动 Grab/Snap 已有；装配成员 sensor（全 sensor 成员合为零质量代理、只发 `TriggerEntered/Exited`，混合成员原子拒绝且世界哈希不变）与成员气动（组合先于合并事务、按面积加权聚合、拆分按成员恢复）已接入；普通刚体的可断连接已接入（`BreakLimit` + typed `BreakReportOutcome`，含失败精确重试与半合并防护）；仍拒绝布偶与降阶接管的所有权冲突，完整 Demo 和目标性能验收未完成 |
| M11 | 力场子系统 + GPU 采样 + 风扇/推进器/浮力部件 + 断裂连锁 | 自建载具可驾驶/飞行、受击解体 | 🟡 core field/GPU sampler、XPBD 每子步 provider 与 ECS 显式 GPU runtime、ForceField、AeroSurface/Thruster/Buoyancy 生命周期桥已有；风场采样已改为每固定步一次 dispatch + 一次批量回读，host sync 数与刚体数无关（1/64/512/4096 探针均 5 步 5 同步），CPU XPBD 消费同一批样本；仍是批量回读而非常驻零拷贝；破坏连锁、跨层 Demo 和目标性能验收未完成 |
| M12 | 刚体/多体气动：各向异性阻力面元 + 翼面升力/失速 + 推进反扭矩 + 浮力（空气/水）+ 空间风场/滑流/地面效应 + 附加质量 | 自建飞行器可滑翔/配平飞行、气球浮空、水上载具 | 🟡 升阻/失速、推进反扭矩、浮力、附加质量、Magnus 等 core 原语与 ECS 生命周期桥已有；`aero::AeroScene` 以单值拥有介质/风切变/阵风/湍流/地面效应/固定与拖尾 wake/逐体模型，`install` 事务式安装并以 13 类 typed 错误拒绝（拒绝后世界哈希不变），GPU 风场采样单 dispatch 单同步且与 CPU 采样 parity（速度 7.15e-6、wrench 2.53e-7 相对），三项数值 Demo（滑翔比 50.168/配平 7.175°、CG 后移 0.40 m 失稳 330.13°、气球吃水 0.3958 vs 0.4000、船吃水 0.3000/3.171 s 收敛）与 200/400/800 跨层阶梯已过；ECS 固定步的批式接线已落地（`aero_batch` 三重调度钉：编译期 `SYNC_PRECEDES_STEP`、运行时 composition 世代校验、结构上位于 `PhysicsSystems::Step` 内；`CpuFlowBatch` headless 下 0 同步，GPU 采样器由调用方注入）；完整场景与 GPU 常驻零拷贝验收未完成 |
| M13 | 角色布偶：球关节 swing-twist 椭圆锥限/扭限 + 软限位 + 关节摩擦 + 位姿伺服 drive + RagdollBuilder | 人形布偶命中反应自然、不穿模不软面条、受击可配主动驱动 | 🟡 布偶本体已验收：资产转换 16 类类型化拒绝且拒绝时世界指纹不变、完整碰撞场景（地面 + 相邻排除带 0.02 m 的非相邻自碰撞）、落地收敛 0.0081 m/s / 穿透 1.93 mm、折臂峰值 5.0 m/s 收回 0.0056 m/s、200:1 质量比稳定、确定性哈希与快照续跑一致；位姿伺服受频率限制（3 Hz 最大局部误差 0.309 rad，抬高到 6 Hz 反而恶化到 1.033 rad + 49.4 rad/s 残余抖动）。**未**完成：100 具 60fps（实测 6 具 median 6.85–7.32 ms、8 具 12.03 ms、32 具 126–132 ms，全对近似 4×/倍）与 GPU 群体布偶 |
| M14 | 降阶坐标铰接：Featherstone ABA O(n) 正向动力学 + 广义坐标限位/马达 + 与 XPBD 接触耦合 | 长机械臂/角色强铰接链极大质量比零漂移、少子步稳定 | 🟡 core、ECS 生命周期/输入/snapshot、XPBD 自动混合接触及断裂后的最大坐标/ECS 实体接管均已有实现；接管支持非零 COM/完整惯量、有限值重力覆盖及多 collider attachment 的逐叶策略和来源映射，Fixed/Spherical 马达与 enabled limits 已在最大坐标侧落地；reduced 独有的 `damping`/`armature` 已按最大坐标 `JointDesc::joint_damping`/`JointDesc::joint_armature` 同语义接管（非法值仍以 `InvalidDamping`/`InvalidArmature` 类型化拒绝）；GPU 多链、完整场景和目标性能验收未完成 |
| M15 | 布料拓扑撕裂：顶点分裂 + 裂纹前沿 + 穿刺 + 各向异性织物 + 渲染网格缝合 + GPU 拓扑变更 | 旗帜被弹片撕开真实裂口、刀划布、撕裂口参与自碰撞 | 🟡 版本化 topology payload、core 原子 consumer、ECS 生命周期/重试桥、render-app 原生 Mesh 转换及 Assets/SceneRegistry/draw queue 提交已有；GPU 拓扑重排以版本化表 + host twin + 单写者契约落地，CPU/GPU parity 逐字节无容差，重建后 host sync 计数恒 0；CCD/BVH 的生产 consumer 与完整场景验收未完成 |

关键预留原则：Tier S/A 的功能现在只在 trait Solver、DriveMode、序列化、后端抽象四个扩展点"留好插槽"，M0/M1 不实现，避免过度设计拖慢主线。

> 实现现状补充（截至编码推进）：
> - CCD 已从纯线性 shape-cast 升级为 rotational conservative-advancement（线性+角向守恒上界，支持纯自转触发与 position+orientation 两段回绕）。
> - 布料-刚体双向耦合原语已落地（`CouplingBody` / `resolve_two_way_coupling`：逆质量加权接触分配 + 反作用冲量累积），并有 WGSL 孪生与真机 parity（`prism_physics_gpu::cloth::coupling`、`prism_volumetric_gpu`）。核心 pipeline glue 也已落地：`PhysicsWorld::resolve_cloth_coupling` 会从刚体 collider 构造 bounded proxy，执行耦合并把线性/可选角向反作用写回刚体；`prism_physics_core` 的 rigid-coupling 回归测试通过。软体粒子状态的核心所有权与固定步接线也已补齐：`PhysicsWorld::soft_bodies` 通过 `SoftBodyHandle` / `SoftBodyStorage` 持有项目无关的 `SoftBody`，`XpbdSolver` 在每个固定 substep 按确定性槽位顺序执行“软体预测/投影 → proxy gather → two-way coupling → reaction writeback → 粒子速度恢复”。

### 22.1 M3 分岛性能与分配回归（2026-10-22）

分岛成员和 contact/joint/ragdoll 索引改为连续 offsets + indices，不为每个小岛
各分配一个 Vec；求解只为实际参与约束的动态体建立成员表。相邻小岛按
128 个成员/约束工作单元合批，超大连通分量不拆分，共用的 static/kinematic
分隔体在一批中只复制一次。每个 contact 的最多 4 个工作点 inline 存放，scratch
clone 不再逐 contact 分配。岛顺序、岛内约束顺序和动态体写回顺序不变。

同机前后配对 release 基准：macOS/aarch64、8 Rayon worker、`parallel` feature、
island parallel 开启、intra-island coloring 关闭、`dt=0.016666668`、4 substeps，
`independent_field_100x100`（10,000 dynamic + 1 static），warmup 120、samples 180；
setup 和验证不计时，延迟为 nearest-rank 毫秒。

| 状态 | 版本 | P50 | P95 | P99 | 超过 16.667 ms |
|---|---|---|---|---|---|
| 全醒，末帧 10,000 awake | 优化前 | 66.069 | 84.221 | 220.775 | 180/180 |
| 全醒，末帧 10,000 awake | 优化后 | 33.177 | 36.921 | 43.830 | 180/180 |
| 睡眠，末帧 0 awake | 优化前 | 26.126 | 26.876 | 29.500 | 180/180 |
| 睡眠，末帧 0 awake | 优化后 | 22.235 | 23.049 | 25.118 | 180/180 |

优化前为 `1ad8444519d42f8409bc6bc3b03f090dd25a1445`，优化后在隔离的 core/geometry
源码工作区运行，该日志的 CPU 型号和 git revision 元数据为 unavailable；相关五个
实现文件与主工作区比对一致，但不能将其表述为精确提交、全 workspace 或其他硬件结果。
当前 checkout 的复现入口如下（结果受设备、构建版本及并行负载影响）：

```sh
PRISM_BENCH_WARMUP=120 PRISM_BENCH_SAMPLES=180 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_INCREMENTAL=0 cargo bench --offline -j 1 -p prism_physics_core --bench scale_10k --features parallel
```

`island_allocation` 回归的线程局部 System allocator 计数：64/8192 个独立分量的
`IslandBuilder::build` 分配为 9/16 次，`SolveIslands::build` 为 15/22 次；4096 个
contact 工作集只分配 1 个外层 buffer，逐 contact clone 为 0 次；4096 小岛的串行
scratch 批路径为 1224 次，断言要求小于岛数的一半。该计数不含 Rayon worker TLS，
不代表全帧零分配。位一致回归覆盖共享 static/运动 kinematic、交错槽位、重力覆盖、
ragdoll、关节反力、睡眠及大岛边界，并比较单岛参考/批处理/4 worker 路径。

### 22.2 M3 十点万刚体收敛（2026-12-28）

这一轮把 M3 的"卡在 33 ms"推到"睡眠进预算、全醒 median 进预算、尾巴受限于机器"，
并把结论写成可复查的测量而不只是更快的数字。判定口径：**同一二进制在同一机器上的
配对差**才算证据；绝对毫秒数只作参考，因为本轮期间机器同时承载其他构建，p50 在同一
二进制上摆动 18.9–30.3 ms、p99 摆动 39–215 ms。

| 状态 | 指标 | 基线 | 现在 | 超 16.667 ms |
|---|---|---|---|---|
| 全睡（末帧 0 awake） | mean | 24.925 ms | 0.37 ms | 0/600 |
| 全睡（末帧 0 awake） | P99 | 25.118 ms | 0.35–0.62 ms | 0/600 |
| 全醒（10,000 awake） | median P50 | 40.727 ms | 16.76 ms | 仍有超帧 |
| 全醒（10,000 awake） | P99 | 83.185 ms | 19.4–36.8 ms | 仍有超帧 |

落地手段（每项都保持岛顺序、岛内约束顺序与动态体写回顺序不变，位一致回归覆盖）：
分配自由的窄相位与 GJK 距离查询（`Simplex`/`Reduction` 原地归约，64 次查询 0 分配）、
全静止早退（跳过整条接触流水线）、`GatherSource` 改为只读切片让 gather 进并行区、
跨子步复用 `IslandSolvePool`、持久胖 AABB 宽相 + `PairDeltaCache`（**不是**增量重算，
文档已如此标注）、扁平 `Vec<BroadPhasePair>` + `sort_unstable`/`dedup`、
`SCRATCH_BATCH_TARGET_WORK=512`、以及把平面窄相位与约束构建按 `PLANE_CHUNK=1024` /
manifold 切片并行（结果按 chunk 序拼接，故输出仍是串行 plane-major 升序）。

并行切片自己的成绩单必须说清：配对中位数只快约 0.6 ms（p50 median 19.54→18.88，
mean 21.17→20.07），落在噪声内但一致为正，且逐帧世界哈希与接触事件完全一致，因此保留；
但真正的判定来自 `sample`：主线程 busy 从 49% 降到 24.6%（约 2.4 ms 工作迁出串行段），
而帧时没跟着降 ⇒ 帧现在被**岛求解关键路径**加调度等待限制，而不是窄相位。
`detect_contacts_into` 里主线程 137 个采样是等平面 pass、44 个才是计算，`generate_pairs`
只占约 29。

因此本 milestone 的未完成项被重述为：全醒 P95/P99 的改善属于岛求解关键路径与并行调度，
不属于再加窄相位线程；`pkg/prism_physics_core/src/lib.rs:29` 是 `#![forbid(unsafe_code)]`，
就地求解需要复制最热数学或做 chunked 重构。在 8 核、debug-profile、零 `unsafe` 条件下把
10k 全醒压进 16.667 ms 的稳定帧，目前没有证据支持；已测到的最好 median 是 16.76 ms。

```sh
PRISM_BENCH_SCENE=field PRISM_BENCH_MODE=awake PRISM_BENCH_WARMUP=300 PRISM_BENCH_SAMPLES=600 \
PRISM_BENCH_PARALLEL_PLANES=true PRISM_BENCH_PARALLEL_BUILD=true \
CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo bench --offline -j 1 -p prism_physics_core --bench scale_10k --features parallel
```

`parallel_plane_detection` / `parallel_contact_build` 只在 `parallel` feature 下有效：
没有该 feature 时构建里根本没有线程池，这两个开关是**惰性**的（设置了也不会被静默当成已生效）。

### 22.x 世界级软体所有权与固定 substep 接线

核心 kernel 的端到端生命周期与可选 ECS 所有权桥已存在；它们不是 cloth gameplay 或完整资产/渲染资源系统：

- `PhysicsWorld::spawn_soft_body` 把调用方构造好的 `SoftBody` 放入代际句柄存储；存储只知道粒子、约束和 solver 配置，不知道 cloth、角色、材质或玩法类型。
- `XpbdSolver` 对每个 live slot 按升序固定顺序处理。软体先完成一个与刚体相同的固定 substep 的预测和内部约束投影，再按 `gather_rigid_proxies -> resolve_two_way_coupling -> reaction writeback` 执行耦合，最后用耦合后的位移恢复粒子速度。
- 默认 `ClothRigidCouplingConfig::disabled()` 不进入 proxy/coupling/writeback 阶段；无世界软体时刚体路径保持原有 bit-identical。软体自身的空存储、确定性重放和 clone 边界已有回归测试。
- ECS 所有权已接入：`SoftBodyBinding` 提供 authoring 模板，`PhysicsBindings` 维护 entity 与代际 `SoftBodyHandle` 双向映射；固定 Sync 创建或替换 world-owned 软体，组件移除/实体销毁会回收自有实例，非法 authoring 与失效句柄有诊断和清理路径。实时粒子状态从 world resource 读取，不回写 authoring 模板。
- 仍未纳入完整验收：软体资产层装载与渲染网格回写、GPU 粒子/约束后端及 CPU/GPU 同步、网络复制与全世界快照磁盘资产集成。固定步 ECS 调度与软体轨迹磁盘 CRC 已有，不能再整体列为缺失；后续消费方仍须通过契约接入，不能在 `prism_physics_core` 内硬编码。

---

## 23. 关键扩展点清单

这些是必须在 M0/M1 就固化下来的接口，后续所有高级功能都挂在其上，避免返工：
1. trait Solver + SolverRegistry：多求解器（XPBD/VBD/PD/MPM/FLIP）派发点。
2. trait PhysicsBackend：CPU/GPU 后端切换点。
3. enum DriveMode：Realtime/Offline/Playback（离线模式）分派点。
4. 状态组件 Reflect + Serialize：缓存/回滚/回放共用的序列化地基。
5. trait Constraint：约束原语扩展点（含 DSL 编译目标）。
6. Island 抽象：并行 + 时间操控 + 局部休眠的作用域单位。
7. ColliderShape 资源句柄：几何共享与凸分解/SDF 承载点。
8. AssemblyGraph + CompoundBody：运行时可逆的连接图与复合体合并/拆分作用域（动态装配、破坏重组的真相源，见 §24）。

---

## 24. 动态装配与可构造结构（刚体组装 / 复合体合并 / 可断关节 / 力场驱动）

> **定位**：物理内核层对"运行时把若干刚体吸附、拼接、焊成一个可整体仿真的结构，并可受力驱动/断裂/拆解"的完整支撑——即《塞尔达：王国之泪》"究极手（Ultrahand）"、载具搭建、破坏重组等玩法所依赖的**底层物理能力**。本节只定义物理原语（几何/约束/求解/数据），不涉及任何玩法语义（吸附 UI、组装目录、输入、网络裁定），后者由 Gameplay 层调用本节 API 实现。

### 24.1 对标与借鉴

| 项目 | 可借鉴点 | Prism 取舍 |
|---|---|---|
| Zelda: TotK（Ultrahand/Zonai） | 吸附对齐手感、焊接即时成体、整体物理一致 | 吸附走几何特征对齐原语；焊接走复合体合并而非纯关节网络 |
| UE5 Chaos（GeometryCollection / Clustering） | cluster 聚簇层级、union/强度阈值破碎、proxy 简化 | 装配图 = cluster 的运行时可逆版本；断裂复用阈值+事件管线 |
| PhysX 5（Aggregate / Articulation） | aggregate 降低 broad-phase 自碰撞对、articulation 关节链刚性 | 复合体合并借鉴 aggregate 的 self-collision 屏蔽与单岛调度 |
| Besiege / Trailmakers / Scrap Mechanic | 大量部件实时搭建的稳定性与性能 | 合并刚体 + 可断连接是其稳定性关键，直接作为一等能力 |
| Teardown | 体素结构连通性断裂 + 实时重算 | 连通性走并查集增量，断裂触发子图分裂 |
| Media Molecule *Dreams* | 玩家创作物的通用约束/焊接 | 焊接 = 退化为 0-DOF 的 `FixedJoint`，统一进 XPBD |

### 24.2 核心抽象：装配图与复合刚体

```
AssemblyGraph                     // 运行时可逆的"连接关系图"
  nodes: Vec<BodyHandle>          // 参与装配的刚体（零件）
  edges: Vec<Connection>          // 连接（焊接/铰接/可断）
  components: UnionFind           // 连通分量 = 一个待合并的复合体

Connection
  a, b: BodyHandle
  kind: FixedJoint | RevoluteJoint | PrismaticJoint | ...
  breakable: Option<BreakLimit>   // 断裂阈值（见 24.4）

CompoundBody                      // 由一个连通分量烘焙而成的单一刚体
  parts: Vec<(BodyHandle, Isometry)>  // 零件在复合体局部系的相对位姿
  merged_mass, merged_com, merged_inertia
  aggregated_collider: ColliderShape  // 复合碰撞体（子形状聚合）
```

两种运行形态，可按连通分量规模自动切换：

- **关节网络形态（Soft）**：连接保留为 XPBD 关节，零件各为独立 Dynamic 刚体。保留连接处微弹性与可断性，适合小规模（≤ 阈值 N 个零件）或需要"受力会变形/散架"的结构。
- **复合体形态（Rigid）**：把连通分量烘焙成**单一刚体**（合并质量/质心/惯性 + 聚合碰撞体），零件降为该刚体的从属几何。彻底消除内部关节求解，稳定性与性能达到单刚体水平，适合大型载具/建筑。

### 24.3 复合体合并与拆分（核心新增能力）

**合并（Bake）管线**（`merge_component(graph, root) -> CompoundBody`）：

1. 遍历连通分量，取各零件 `Isometry` 换算到复合体局部系。
2. 合并质量：`M = Σ mᵢ`；质心 `C = (Σ mᵢ·cᵢ)/M`。
3. 合并惯性：各零件惯性张量经**平行轴定理**平移到 `C`、旋转到复合体系后相加，得 `I`；对称化 + 特征分解得主轴与 `inv_inertia`（复用 `collider/inertia`）。
4. 聚合碰撞体：子形状以相对位姿组成 `Compound` 形状；凹面零件先走既有凸分解（`collider/decompose`）。
5. 内部对屏蔽：复合体内部零件间**不做自碰撞**（借鉴 PhysX aggregate），broad-phase 以单一代理 AABB 参与。

**拆分（Split）**：断开一条连接或删除一个零件时，在装配图上做**增量并查集**判定连通性是否分裂：

- 若仍连通：局部重烘焙受影响复合体（只重算质量属性与聚合 AABB，几何增量更新）。
- 若分裂为多个分量：按新分量各自重烘焙为独立复合体，**线动量/角动量按质量与位置守恒重分配**到新复合体（避免断裂瞬间速度跳变）。

**可逆性**：装配图是真相源，复合体是其派生缓存。合并/拆分均为纯函数式重建，天然支持快照回滚（§14/§18）与编辑器 Undo。

### 24.4 可断关节（Breakable Joints）

core 已有 `BreakLimit` 与 world-owned 可断关节注册/求解路径；以下是完整设计契约，不表示普通 `RigidBody` 合并装配已支持这些连接的生命周期迁移：

core 的固定子步断裂结算已支持跨多个合并装配体的一次性预验证和提交：
先验证全部载荷、疲劳策略、图恢复、代际句柄分配和待施力映射，再修改世界。
任一装配体失败不会提前消费疲劳、禁用关节、退休其他 proxy 或占用句柄；
成功后发布排序稳定的 `AssemblySplitReport` 原成员到新句柄映射。
自动求解边界失败时，`JointBoundaryFailure` 保留已完成子步的精确冲量与 dt，
`retry_joint_boundary` 只重试结算，不重复积分或施力；失败未修复前 XPBD
普通、外部接触及场采样入口均不再推进。多 proxy 原子性、力矩守恒、重复拒绝、
修复后单次重试及 snapshot/hash 一致性已有回归。
被合并体折叠的内部关节不参与 XPBD 投影。现有
`PhysicsWorld::apply_assembly_member_wrenches` 接收原成员 COM 上的真实力/纯力矩，
以完整惯量和刚体加速度恢复树形连接的反力，再与求解器载荷在同一子步边界结算。
该路径支持 2..=256 个 dynamic 成员、零 compliance 的 FixedJoint 树及最多 4096
条待消费载荷；循环/柔性连接在修改世界前拒绝，不虚构刚度分配。成员载荷只消费
一次，快照保留待消费队列；失败边界保留精确载荷和 dt，重试不重复积分或施力。
18 项定向回归覆盖净合力为零的成员拉力断裂、偏心力矩、完整惯量、选择性断边、
疲劳、原子失败重试、快照和外部 backend 接线，不依赖手工注入关节反力。
这仍不是完整验收：碰撞/场/气动的成员载荷来源自动追踪、冲量及旋转惯性预载、
循环/柔性结构的载荷分配、按存活连通分量自动局部重烘焙仍缺。现有存活分量
可由调用方显式重新合并，不能把该测试当作自动重烘焙或完整碰撞场景证据。

```
BreakLimit
  max_force:  f32         // 累积线性约束冲量阈值（N·s/子步 换算到力）
  max_torque: f32         // 累积角向约束冲量阈值
  fatigue: Option<Fatigue>// 可选：疲劳/塑性（反复受力累积损伤后降低阈值）
```

- 求解时读取该关节本子步累积的拉格朗日乘子 `λ`（XPBD 已有），换算为等效力/力矩；超限则标记断裂。
- 断裂在**子步末统一结算**（避免求解中途改拓扑破坏确定性），产出 `JointBrokenEvent{ joint, impulse, position }`，供 §13 破坏系统/VFX/音频订阅。
- 与破坏系统衔接：焊接连接断裂可触发局部 Voronoi 裂纹（§13），形成"受力过大 → 焊点崩开 → 碎裂"的连锁。
- 塑性可选：超弹性限但未达断裂限时，连接产生永久偏移（bending/stretch 残余），模拟金属弯折。

### 24.5 吸附装配几何原语（物理侧，非玩法）

吸附"对齐"本质是几何求解，放在物理层作为 `SpatialQuery` 扩展提供；"要不要吸附、吸附提示 UI、确认输入"属玩法层。

- **特征提取**：从 `ColliderShape` 预计算可吸附特征——面（中心+法线+外接）、边、预定义**锚点**（`AttachPoint{ local_pos, local_normal, tag }`，随几何资源烘焙，可被编辑器/资产标注）。
- **对齐求解**（`solve_snap(moving, targets, policy) -> Option<Isometry>`）：
  - 面-面：令动件候选面贴合目标面（法线反向对齐 + 面内投影贴近），返回达成贴合所需的目标位姿。
  - 锚点-锚点：法线相对对齐 + 位置重合，产出规整拼接（载具/部件首选）。
  - 返回"预吸附位姿 + 吸附质量评分"，玩法层据此渲染 ghost 预览并决定是否确认。
- **预览即查询**：ghost 预览不改物理状态，仅走 `shapecast/overlap/project` 判断落点是否被遮挡/穿插；确认后玩法层才调用 `connect()` 建连接或 `merge_component()` 成体。

### 24.6 柔性抓取 / 操纵原语（Grab / Drive）

"举起物体悬浮在手上"通过有界力/力矩驱动，使目标保持参与普通碰撞求解；不通过 teleport 或关闭碰撞实现抓取。真实场景中是否穿透仍须按速度、子步、CCD 和内容验收，不能仅由驱动原语的存在保证：

```
GrabDrive                         // 把目标刚体柔性拉向一个运动学"手点"
  target: BodyHandle
  anchor_world: Isometry          // 玩法层每帧写入的期望位姿
  linear_compliance, angular_compliance   // 柔度=弹簧软硬
  max_force, max_torque           // 力/力矩幅值上限（N / N·m）
  max_linear_speed, max_angular_speed      // 速度上限
```

- core `GrabDrive` 计算有界 wrench，经 `apply_force/apply_torque` 在子步预测前施加，不创建辅助运动学 body 或 FixedJoint。有限输入和中间运算经过校验；零输出不会无故唤醒休眠体。
- ECS `EcsGrabDrive` 支持世界 Pose 和实体间 Snap；Snap 每个子步重新采样接收体的实时位姿。源实体按完整代际 Entity 稳定排序，缺失/失效/自代理目标提供诊断，不静默 teleport。
- 举着普通刚体装配成员时，将成员 authored frame 的目标换算到 proxy COM frame；完整旋转和位置偏移均参与换算。GPU 场采样拒绝本子步时，恢复调用方待施力及抓取/持续力引发的休眠状态变更，再允许重试。

### 24.7 外力 / 冲量命令 API（内核新增）

core 运行时已有**力累加器**及世界系施力/力矩/冲量 API，不再局限于 `set_velocity/set_position`：

```
world.apply_force(body, force, point)      // 世界系力（可偏心产生力矩）
world.apply_torque(body, torque)
world.apply_impulse(body, impulse, point)  // 瞬时冲量
world.apply_force_field(field)             // 见 24.8
```

- 力在子步预测前累加进 `f_ext`（对齐现有 `x* = x + v·dt + (f_ext/m)·dt²`），子步末清零。
- **命令队列**：所有施力经命令队列在子步边界统一应用（对齐 §12 异步管线），保证确定性与无锁写入。

### 24.8 力场系统深化（Fields）

§9 的"力场"升级为一等子系统，服务风扇/推进器/浮力/爆炸/涡流等功能部件：

```
Field
  shape: Aabb | Sphere | Cone | Sdf | Global   // 作用域
  falloff: Const | Linear | InvSquare          // 衰减
  effect: Force(dir) | Radial(push/pull) | Vortex(axis) | Buoyancy(fluid_density) | Drag
  mask: CollisionLayers                         // 只作用于匹配层
```

- 采样：broad-phase 用作用域 AABB 粗筛命中刚体/粒子，按衰减算每体受力，经力累加器注入（24.7）。
- **功能部件即力场**：风扇/推进器 = 挂一个 `Cone/Force` 场随刚体位姿移动；浮力 = 水体 AABB 内 `Buoyancy` 场（与 §8 流体耦合或解析近似二选一）。
- GPU：力场采样是 per-body 独立计算，天然并行，纳入 §11 GPU-Driven 管线，与粒子力场共用内核。

### 24.9 性能工程

- **形态自适应**：按连通分量零件数与"是否需要内部柔性"自动在关节网络 ↔ 复合体之间切换；大型稳定结构一律烘成单刚体，broad-phase/求解降到 O(单体)。
- **Aggregate 自碰撞屏蔽**：复合体内部零件对不进 narrow-phase，大幅削减接触对（Besiege/PhysX 的关键优化）。
- **增量重烘焙**：合并/拆分只重算受影响分量的质量属性与聚合 AABB，几何缓存复用；避免全图重建。
- **装配体睡眠**：复合体作为单一 Island 参与睡眠/唤醒（§3.5 warm-start、§10 LOD）；静止载具零成本。
- **GPU 批处理**：合并后的质量属性与力场采样可批量在 GPU 计算（§11），CPU 只发命令。
- **确定性**：合并顺序、并查集遍历、断裂结算全部走稳定排序（§18），合并/拆分可位一致复现。

### 24.10 易用性分层

- **概念 API（尚未作为 M10 生产验收）**：

```rust
// 把两个刚体焊成一个复合体
let asm = commands.spawn(Assembly::default()).id();
commands.entity(asm).insert(Weld::new(part_a, part_b));   // 焊接
// 柔性抓取：每帧写 anchor 即可
commands.entity(crate_entity).insert(GrabDrive::to(hand_pose).soft());
```

- **组件族**（ECS 原生、可 reflect/序列化/热重载）：`Assembly` / `Weld` / `BreakableJoint{max_force,max_torque}` / `GrabDrive` / `Field` / `AttachPoints`。
- **编辑器与调试**：锚点可视化编辑；复合体质心/主惯性轴/聚合 AABB 叠加显示；连接受力热力图与"接近断裂"高亮；装配图连通分量着色；吸附候选 ghost 预览。
- **数据驱动**：`BreakLimit`、`compliance`、`AttachPoint` 均可由几何资源/DataAsset 烘焙并热重载调参。

### 24.11 确定性与网络

- 装配图与复合体派生缓存全部纳入状态序列化（§18、扩展点 4），`SnapshotRing` 回滚时随刚体状态一并恢复/重建。
- 合并/拆分/断裂为确定性纯函数，rollback 重放时按相同命令序列产生相同拓扑，不引入 desync；断裂事件参与状态哈希校验。

### 24.12 落地映射与里程碑

- **Crate**：几何特征/对齐原语入 `prism_physics_geometry`；装配图/复合体合并/可断关节/力场/力累加器入 `prism_physics_core`（新增 `assembly`、`field`、`force` 模块）；GPU 力场采样入 `prism_physics_gpu`。
- **里程碑**（接 §22）：
  - **M10 动态装配**：力累加器 + `apply_force/impulse`、`FixedJoint`→通用可断关节、装配图 + 复合体合并/拆分、吸附几何原语、`GrabDrive`。验收：实时搭建≥200 零件载具稳定 60fps、焊点受力可断、抓取不穿墙。
  - **M11 力场与功能部件**：Field 子系统 + GPU 采样、风扇/推进器/浮力部件、与破坏系统（§13）断裂连锁。验收：可驱动自建载具行驶/飞行、受击解体。

### 24.13 验收 Demo（接 §19 基准套件）

- "究极手"沙盒：抓取/旋转/吸附对齐/焊接/拆解全链路，含 ghost 预览与断裂连锁。
- 载具搭建：轮（Revolute+Motor）+ 推进器（Field）+ 车身（复合体），可驾驶、碰撞受力解体后零件独立物理。
- 压力基准：500+ 零件结构的合并/拆分帧耗时、断裂风暴（批量焊点同帧崩开）确定性与性能看板。

---

## 25. 气动力系统（Aerodynamics：刚体 / 多体空气动力学）

> 定位：§9「气动/浮力」与 §24.8「力场」的深化落地。软体/布料气动已在 `prism_physics_core::soft::aero` 工业级实现（逐三角面阻力+升力、`WindField`/`AeroParams`、确定性湍流、Jacobi GPU 孪生）。本节补齐**刚体与多体**空气动力学，支撑究极手级自建载具的滑翔/飞行/推进/浮空。无 CFD、无 AI/ML。

### 25.1 对标与借鉴

| 项目 | 借鉴点 |
|---|---|
| Zelda TotK | 功能部件（风扇/螺旋桨/气球/火箭）= 解析力/浮力而非全 CFD；性价比最高的落地范式 |
| Besiege / Trailmakers / Juno(SR2) | 逐部件翼面升阻曲线 + 推进器 + 浮力，部件化、可组装的"玩具级可玩"气动 |
| MS Flight Simulator | 面元化（surface-element）气动 + 空间风场/热气流 + 地面效应，高拟真上界 |
| War Thunder (Gaijin DM) | 多翼面升阻 + 失速 + 操纵面，确定性联机下的气动 |
| KSP / FAR | 基于横截面的解析气动 + 稳定性参考 |
| UE5 Chaos / PhysX / Jolt | 刚体层通常只给各向同性 drag + 浮力，升力/推力交上层；本节在内核直接提供面元/部件级，形成差异化 |

设计原则：**解析优先、面元可选、场耦合封顶**——用最低成本得到"读起来对"的飞行手感，再按需提精度。

### 25.2 现状与差距

- ✅ 已有：软体/布料逐面气动（`soft::aero`）；刚体 `aero` 的面元升阻、`LiftCurve` 攻角/平滑失速、操纵面、推进反扭矩、空气/水浮力、附加质量与 Magnus 原语；解析 `WindField`、阵风/湍流、`Slipstream`/`Downwash` wake 和地面效应原语。ECS `RigidBodyAero(AeroBodyConfig)` 在固定 Sync 阶段注册、替换、移除，core 在 XPBD 子步评估，并先汇集活动推进器 wake 再计算各刚体受力。
- 仍待完整接线与验收：气动 GPU 空间风场采样、资产/编辑器调参、复杂飞行/水上场景的模型校准、跨层回归、Demo 与性能数据。ECS 已有 `AeroFunctionalComponents` 聚合组件，以及独立 `AeroSurfaceComponent` / `AeroThrusterComponent` / `AeroBuoyancyComponent`，通过显式 generational target 绑定普通刚体；支持编辑、移除、重定向与失效清理。不等于编辑器 authoring、GPU 风场消费或完整气动生产链已经完成。
- `linear_damping` / `angular_damping`（`dynamics/integrator.rs`）仍只是速度阻尼，**非真实气动**。下文为分层设计与验收规格；设计名 `AeroCurve` / `WindField3D` 不等于当前同名公共 API，现有入口以 `aero` 导出为准。

### 25.3 保真度分层（三档 LOD，可逐体选择）

```
L0 解析部件力  Thruster / Buoyancy / 各向异性 Drag           // 最省，TotK 范式
L1 面元气动    AeroSurface 面元集（升阻 + 攻角曲线 + 失速）    // Besiege/MSFS 范式
L2 场耦合气动  面元 + 空间 WindField 采样 + 下洗 + 地面效应     // 高拟真
```

- 每刚体一个 `AeroLod` 标签，随距离/重要度/速度自适应降级（接 §10 空间 LOD）。
- L0→L2 共享同一套系数定义（复用软体 `AeroParams` 的 drag/lift 语义），避免双份调参。

### 25.4 气动面元 AeroSurface（刚体形阻 + 翼面升力 + 失速）

数据结构（随刚体位姿刚性移动的局部面元）：

```
AeroSurface
  local_pos: Vec3        // 压心（局部系）
  normal:    Vec3        // 面法线（局部系）
  area:      Real
  chord:     Real        // 弦长，用于力矩/地面效应
  curve:     AeroCurve   // 攻角→(Cl,Cd)，解析或查表
  flap:      Option<ControlSurface>   // 操纵面偏转，改变有效攻角/弯度
```

每面元力（世界系）：

```
v_rel  = v_wind - (v_body + ω × r)          // 相对来流，r = 压心相对质心
q      = 0.5 · ρ · |v_rel|²                 // 动压
α      = angle(v_rel, surface_plane)        // 攻角
F_lift = q · area · Cl(α) · ê_lift          // ê_lift ⊥ v_rel
F_drag = q · area · Cd(α) · ê_drag          // ê_drag ∥ v_rel
τ      = r × (F_lift + F_drag)              // 偏心→力矩，经 24.7 施力
```

- **攻角曲线 `AeroCurve`**：小角薄翼解析 `Cl = 2π·sin α` 或查表；**失速**用一段式混合——过临界攻角 `α_s` 后向平板模型（`Cl→sin2α`、`Cd→1−cos2α`）C¹ 连续过渡，避免升力悬崖导致数值炸裂。
- **形阻退化**：无升力面（`Cl≡0`）即纯方向性阻力板；一组正交面元即可近似任意凸体的各向异性阻力（远比各向同性 damping 真实）。
- **自动面元**：可由碰撞体凸包面/包围盒六面烘焙默认阻力面元集；用户只在需要翼时手标机翼面元。

### 25.5 推进部件 Thruster（风扇 / 螺旋桨 / 喷气）

```
Thruster
  local_pose:      (pos, dir)                  // 推力作用点与方向（局部系）
  thrust:          Real | Curve(rpm|throttle)  // 定推力或曲线
  reaction_torque: Real                        // 反扭矩系数（单桨配平关键）
  slipstream:      Option<SlipstreamField>     // 向后喷出的风场（见 25.9/25.10）
```

- 推力 `F = thrust · dir_world`，偏心施于作用点产生俯仰/偏航力矩（24.7）。
- **反扭矩** `τ = −sign(spin)·reaction_torque·thrust`：真实单旋翼会让机身反转，需双桨反转或尾桨配平——飞行手感的灵魂。
- **滑流**：推进器向后生成一个 `Cone` 风场注入全局风场，可吹动下游布料/刚体/角色（25.10）。

### 25.6 浮力 Buoyancy（空气 / 水，解析 + 流体耦合二选一）

```
Buoyancy
  medium:             Air(ρ_air) | Water(ρ_water)
  volume_source:      ColliderVolume | ExplicitVolume
  center_of_buoyancy: Vec3     // 浮心（局部），与质心错位产生扶正力矩
```

- 解析式（默认、省）：`F_b = −ρ_medium · V_submerged · g`，施于浮心；入水体积由碰撞体与水面平面/高度场求交近似，支持部分浸没线性插值。
- 流体耦合式（高拟真、接 §8）：从 FLIP/APIC 水体读压力积分，与解析二选一。
- **空气浮力** = 气球/热气球：`V·(ρ_air−ρ_gas)·(−g)`，支撑 TotK 气球部件；热气球随温度调 `ρ_gas` 升降。
- 浮心高于质心 → 自动扶正（船/浮筒稳定），数值上是姿态恢复力矩，天然稳。

### 25.7 附加质量 Added Mass（稠密流体加速修正）

- 稠密介质中加速物体要带动周围流体，等效附加惯性 `m_add ≈ C_a·ρ·V`、`I_add` 同理。
- 实现：不显式求解流体，而对**浸没刚体**的有效逆质量/逆惯性做方向性缩放（`M_eff = M + M_add`），直接改 XPBD 预测与冲量响应。空气中 `ρ` 小可忽略，仅水下/高密介质启用。
- 效果：消除水下"过轻乱窜"，让桨/鳍推水"抓得住"；有效质量更大也更稳定。

### 25.8 旋转效应（马格努斯 / 旋转阻尼）

- **旋转气动阻尼**：`τ_damp = −c_rot·ρ·|ω|·ω`，各向同性 `angular_damping` 的物理版，让旋转的桨/物体自然减速。
- **马格努斯**：`F = C_m·ρ·V·(ω × v_rel)`，旋转体侧向升力（旋转桨叶、弧线球）；默认关，按需启用。

### 25.9 空间风场 WindField（可采样场）

把当前「单一全局风速 + 标量湍流」升级为**可采样空间场**（并入 §24.8 Field 子系统）：

```
WindField3D = Σ FieldSource
FieldSource:
  Uniform(dir, speed)              // 全局基风
  Gust(front, period, amp)         // 阵风 / 周期性
  Updraft(column|cone, speed)      // 上升气流（塔 / 温差）
  Vortex(axis, strength, radius)   // 龙卷 / 涡
  Noise(curl-noise, octaves)       // 无散度湍流
  Slipstream(from Thruster)        // 推进器尾流
sample(p) -> Vec3                  // 稀疏网格 / 解析叠加，供面元查来流
```

- **curl-noise** 做湍流：天然无散度，视觉自然且不引入人为吹胀（对齐 MSFS/影视流体做法）。
- 采样走稀疏网格 + 解析源叠加，GPU 友好（§11）。软体 `soft::aero` 的 `WindField` 升级为对本场的一次采样，软/刚体共用同一来流。

### 25.10 下洗 / 滑流 / 尾流与地面效应（部件间耦合）

- **滑流/下洗**：推进器把动量注入下游风场，下游面元/布料/角色采样到即被吹动（旋翼下压、喷流推人）。**单向注入**（部件→场→他体）即可，避免 O(n²) 两两耦合。
- **地面效应**：面元距地 `h < chord` 时增升减阻，`Cl·(1+k·chord/h)` 封顶；贴地飞行更稳（直升机/气垫范式）。
- **互扰封顶**：多部件只经共享风场间接耦合，不做显式涡格两两作用，复杂度 O(部件+采样) 而非 O(n²)。

### 25.11 积分与数值稳定

- **半隐式阻尼**：阻力/旋转阻尼用隐式形式（`v ← v/(1+c|v|dt)` 风格）无条件稳定，杜绝大风速下显式爆炸。
- **子步内施加**：气动力经 24.7 力累加器在每子步预测前注入 `f_ext`，与 XPBD 子步一致；高速/大面积体自动提子步数（接 §3.3、§10）。
- **CFL / 钳制**：单步速度增量按 `|Δv| ≤ κ·|v_rel|` 钳制；`q`、`Cl/Cd`、风场采样全程 sanitize（复用 `soft::aero::sanitize` 风格，非有限即零），NaN 安全。
- **失速平滑**：攻角曲线在 `α_s` 两侧 C¹ 连续混合，避免升力阶跃触发抖动。

### 25.12 性能工程

- **保真度 LOD（25.3）**：远/次要/低速体降到 L0 解析甚至纯 damping；仅主角载具/镜头内用 L1/L2。
- **SoA 批处理**：面元/推进器/浮力列按 SoA 布局整帧 SIMD/多线程扫（对齐 §1 DOD、§7 后端）；每面元计算彼此独立、无数据依赖。
- **GPU**：面元力、风场采样、浮力积分均 per-element 独立，纳入 §11 GPU-Driven，与粒子力场共用采样内核；CPU 只发命令。
- **装配体合并**：复合体（§24）合并后面元集随之合并到单刚体，施力对单体，broad-phase/求解不膨胀。
- **休眠**：静止/无风体不跑气动（接 §3.5、§24.9 装配体睡眠）；风场脏标记驱动按需唤醒。
- **缓存**：攻角曲线查表、面元几何、浮力体积预烘焙；风场稀疏网格增量更新。
- **预算**：气动 pass 目标 ≤ 单帧物理 10%；500 面元 + 32 推进器载具不超一个 island 的求解预算。

### 25.13 易用性分层

- **概念 API（尚未作为 M12 生产验收）**：

```rust
// 给刚体挂一片机翼 + 一个风扇即可飞
commands.entity(plane).insert(AeroSurface::wing(area, chord));   // 自动薄翼 + 失速曲线
commands.entity(plane).insert(Thruster::fan(thrust).with_reaction());
// 气球：一行浮空
commands.entity(ball).insert(Buoyancy::air(volume));
```

- **组件族**（ECS 原生、可 reflect/序列化/热重载）：`AeroSurface` / `AeroCurve` / `Thruster` / `Buoyancy` / `AddedMass` / `WindField3D` / `AeroLod`。
- **默认即对**：不标面元时，从碰撞体包围盒自动生成六面各向异性阻力板，使任何刚体"丢进风里会被吹"；标翼面才升级为升力面。
- **编辑器与调试**：面元压心/法线/面积 gizmo；来流矢量与攻角 HUD；升阻力/力矩箭头与失速高亮；风场流线/涡可视化；浮力线与浸没体积叠加。
- **数据驱动**：`AeroCurve`、`thrust`、`ρ_air/ρ_water`、`C_a/C_m` 均由 DataAsset 烘焙，可热重载调手感。

### 25.14 确定性与网络

- 所有气动力为确定性纯函数（稳定排序累加、sanitize、半隐式积分），纳入 §18 状态哈希；风场为参数化解析场，无随机态，rollback 重放位一致。
- 风场源、面元系数、推进器油门进状态序列化（扩展点 4），`SnapshotRing` 回滚随刚体恢复。
- curl-noise 湍流用确定性整数哈希种子（对齐 `soft::aero::turbulence_offset`），联机一致。

### 25.15 落地映射与里程碑（接 §22 / §24.12）

- **Crate**：现有面元/推进/浮力/附加质量/旋转效应与解析风场位于 `prism_physics_core::aero`；与通用 `field` 的进一步整合及 `prism_physics_gpu` 空间采样按后续消费方契约推进。
- **M12 刚体气动**（接 M11 力场）：core 原语与 ECS 刚体级配置生命周期桥已接入，ECS 固定步推进器路径有生命周期测试；这不代表下列阶段全部通过验收。
  - 阶段一（L0）：补齐并验收各向异性 Drag + Thruster（含反扭矩）+ 解析 Buoyancy（空气/水）完整链路。验收：风扇车能跑、气球能浮、物体在风场里被按方向吹。
  - 阶段二（L1）：完整验收 `AeroSurface` 升力 + `AeroCurve` 失速 + 操纵面。验收：自建滑翔翼/飞机可配平飞行、失速可复现不炸。
  - 阶段三（L2）：空间 `WindField3D` GPU 采样（阵风/上升气流/curl 湍流）+ 滑流/下洗 + 地面效应 + 附加质量跨层接线。验收：上升气流滑翔、旋翼下压吹动布料/角色、水下推进有质感。
  - 所有阶段仍缺可复现 Demo、完整跨层回归和匹配硬件性能数据；单元测试或固定步推进器切片不等于里程碑验收。

### 25.16 验收 Demo（接 §19 基准套件）

- 滑翔翼：`AeroSurface` 升阻 + 失速，俯冲拉起不发散；上升气流中可盘旋爬升。
- 螺旋桨飞行器：双桨反转配平、单桨不配平则自旋（反扭矩演示）；滑流吹动尾后布旗。
- 浮空与水上：气球升空、热气球调温升降；木筏浮水、浮心扶正、附加质量下的划桨质感。
- 压力/确定性：500 面元 + 风场采样帧耗时看板；联机 rollback 下气动位一致哈希校验。

---

## 26. 关节限位与角色布偶（Swing-Twist 锥限 / 柔韧阻尼 / 布偶稳定）

> 定位：深化 §3.2 关节族。基础 `SphericalJoint`（`joint/kind.rs`）仍只提供点重合 compliance；现有 `SwingTwistJoint` 已补上角度约束与驱动，不能再把球窝角限整体写成缺失。本节记录 swing-twist 分解锥限、软响应、关节摩擦/阻尼、位姿伺服及布偶稳定的设计与待验收目标。纯 XPBD 角位置约束，无 CFD、无 AI/ML。

### 26.1 对标与借鉴

| 项目 | 借鉴点 |
|---|---|
| UE5 PhysicsAsset / PhAT | swing1/swing2 椭圆锥 + twist 独立限位 + soft limit（刚度/阻尼/恢复）；美术在编辑器里刷锥角 |
| PhysX D6 Joint | 6-DOF 可逐轴 Locked/Limited/Free + swing cone + twist 限 + drive；工业事实标准 |
| Jolt `SwingTwistConstraint` | 四元数 swing-twist 分解 + 锥限 + twist 限 + 马达，轻量确定性，最贴合本内核哲学 |
| Havok / Bullet cone-twist | 球窝锥限 + 扭限经典实现，广泛用于布偶 |
| NaturalMotion Euphoria | 主动布偶：关节伺服 drive + 肌肉张力，受击反应自然（手感灵魂） |
| GTA V / RDR2 (Euphoria) | 行为驱动主动布偶：踉跄、护头、抓扶、翻滚起身，被动布偶之上叠行为层 |
| Unity PuppetMaster / Active Ragdoll | 肌肉伺服 + 命中软化 + 主被动混合权重 α，手感调参范式 |
| Overgrowth / Rain World | 程序化姿态驱动，少骨骼也自然，低成本手感 |

设计原则：**球窝分解优先、软限位封顶、驱动可选**——用一个 `SwingTwistLimit` 统一表达锥/扭/软墙，默认被动布偶零配置可用，进阶再挂 drive 做主动反应。

### 26.2 现状与差距

- ✅ 已有：`RevoluteJoint`/`PrismaticJoint` 的 1-DOF 限位与 motor、`SphericalJoint` 点重合 compliance；`SwingTwistJoint` / `SwingTwistConfig` 的椭圆 swing 锥限、twist 范围、`SoftLimit`、摩擦/阻尼、`PoseDrive` 与主动/被动混合，并已有 XPBD 角约束消费路径。
- ✅ 已有：通用 `RagdollBuilder` 生成排序/校验后的 `RagdollDefinition`，提供可选 `HumanoidPreset`、自碰撞过滤策略与质量/惯性条件诊断；这不是完整角色资产/动画管线。
- 仍待完整验收：角色/骨骼资产与动画姿态接线、自碰撞策略在完整场景中的消费与稳定性、极端质量比回归、编辑器工具、GPU 孪生与群体性能。下文 `SwingTwistLimit` / `JointDrive` 等为设计表述，当前具体 API 以 `joint` 导出为准，不把示意接口当作已实现入口。

### 26.3 Swing-Twist 四元数分解

把关节相对姿态分解为"绕扭转轴的扭转" + "离轴的摆动"，避免欧拉角万向锁与顺序歧义：

```
q_rel  = q_a⁻¹ · q_b                      // 关节局部系下 B 相对 A 的姿态
twist 轴 a（取局部 x）：
  p        = (q_rel.xyz · a) · a           // 旋转矢量部分在扭转轴上的投影
  q_twist  = normalize(Quat(q_rel.w, p))   // 退化(w≈0,p≈0)时取单位四元数
  q_swing  = q_rel · q_twist⁻¹             // 剩余摆动分量（扭转轴→目标方向）
```

- `q_swing` 把扭转轴转到当前朝向：由其提取摆动角 `(θ_y, θ_z)`（扭转轴偏离局部 x 的两正交分量）。
- `q_twist` 的转角即扭转角 `φ`，直接喂给复用的 `AngleLimit`（twist 限）。
- 分解是纯代数（一次点积+四元数乘+归一化），无 `asin/atan` 热路径依赖，退化情形显式兜底。

### 26.4 数据结构 SwingTwistLimit

```
SwingTwistLimit
  twist_axis: Vec3            // 关节局部系扭转轴（归一化使用）
  swing_y:    Real            // 椭圆锥半角（绕局部 y），弧度
  swing_z:    Real            // 椭圆锥半角（绕局部 z），弧度；y≠z 即各向异性锥
  twist:      AngleLimit      // 扭转范围（复用现有类型）
  soft:       Option<SoftLimit>   // 软限位：超限区段的刚度/阻尼/恢复
  friction:   Real            // 关节角摩擦（抵抗自由摆动的恒力矩预算）

SoftLimit { compliance: Real, damping: Real, restitution: Real }
```

- **椭圆锥判定**：由 `q_swing` 得 `(θ_y, θ_z)`，违例条件 `(θ_y/swing_y)² + (θ_z/swing_z)² > 1`；超限时沿椭圆法向把摆动投影回锥面，得目标 `q_swing'`，再合成修正后的 `q_rel'`。
- **各向异性**：`swing_y≠swing_z` 表达"前后摆得多、左右摆得少"的真实关节；设 `swing_y=swing_z` 退化为圆锥。
- **锁死/自由**：半角取 `0` → 该向锁死；取 `π` → 自由，统一一个结构覆盖 D6 的 Locked/Limited/Free。

椭圆锥投影（swing 违例时把摆动回投到锥面）：

```
u = (θ_y / swing_y, θ_z / swing_z)        // 归一化摆动坐标
if |u| > 1:                               // 落在椭圆外 → 违例
  s         = 1 / |u|                      // 一阶等比缩回（视觉已足够）
  θ_y',θ_z' = s·θ_y, s·θ_z                 // 需精确时加一次 Newton 求椭圆最近点
  重建 q_swing'，C = 2·angle(q_swing, q_swing')   // 角约束误差，交 XPBD 投影
```
- 一阶等比缩回确定性、便宜；需物理精确最近点时加一次 Newton（椭圆点-距离），仍确定性。

### 26.5 作为 XPBD 角约束求解

- **顺序**：先解点重合（线约束，已有）→ 再解 swing 锥限（角约束）→ 再解 twist 限（1-DOF，复用 Revolute 角限逻辑）。同一子步内按图着色与接触/其它关节同批。
- **硬限位**：违例角位置差 `Δθ` 直接做 XPBD 角修正（`Δλ = -C/(w̃+α̃)`，`α̃=compliance/h²`），`compliance=0` 即硬墙。
- **软限位 SoftLimit**：超限区段用非零 `compliance` + 速度层 `damping`/`restitution`，形成"渐进软墙"，吸收命中冲击、避免布偶在限位处抖/弹飞（对标 PhAT soft constraint）。
- **关节摩擦**：对自由摆动施加有界恒力矩（`|impulse| ≤ friction·h`），让布偶静止时不乱飘、像有组织阻力。

### 26.6 关节 Drive（位姿伺服 / 主动布偶）

```
JointDrive
  target_rotation: Quat      // 目标相对姿态（局部系）
  mode:   Velocity | Position
  max_torque: Real           // 力矩预算（限幅，防注入无界能量）
  compliance: Real           // 0=刚性伺服
```

- 位置模：对 `q_rel→target_rotation` 做 SLERP 误差的 compliant 角修正；速度模：驱动相对角速度至目标。
- 预算语义与现有 `Motor` 一致（`per-sub-step impulse ≤ max_torque·h²`），实现上是球关节版 Motor。
- 用途：受击 recoil、肌肉张力、"半布偶（partial ragdoll）"——上半身被动、驱动维持站姿（对标 Euphoria）。
- **临界阻尼伺服**：等效 PD `τ = k_p·θ_err − k_d·ω`，映射为 `compliance=1/(k_p·h²)`、`damping↔k_d`；默认取临界阻尼 `k_d≈2√(k_p·I_eff)`，不过冲、不发散。
- **混合权重 α**：`0` 全被动、`1` 全驱动，逐关节/逐帧可调（见 §26.9），受击先软化再恢复。

### 26.7 布偶装配与稳定

- **RagdollBuilder**：当前输入稳定 part ID、body 描述、局部锚点与 `SwingTwistJoint`，生成通用定义并支持可选 `HumanoidPreset`；骨骼资产自动转换、collider 生成与完整角色实例化仍按消费方集成，不由 builder 存在推导完成。
- **自碰撞屏蔽**：相邻骨骼用 §24 `Aggregate` 屏蔽相邻自碰撞、保留远端（手打脸要碰、上臂贴肩不要互挤）。
- **质量比鲁棒性**：相邻骨骼逆质量差过大（手指 vs 躯干）易发散——对策：子步 + warm-start + soft limit；提供相邻质量比 clamp 建议（如 ≤10:1）并在 builder 里告警。
- **睡眠**：整条布偶归一个 island，用聚合动能阈值统一休眠/唤醒，防半截抖动。

### 26.8 人形解剖锥角预设（humanoid preset）

以下为骨骼适配层的建议范围（右手系，近似解剖活动度；未来可被 DataAsset 覆盖），不是现有 `HumanoidPreset` 数值的逐项声明，也不代表已有 `RagdollBuilder::humanoid(&skeleton)` 入口：

| 关节 | swing_y | swing_z | twist | 说明 |
|---|---|---|---|---|
| 肩 Shoulder | 90° | 90° | ±60° | 大范围球窝，各向近似等 |
| 肘 Elbow | 0° | 0° | — | 退化为 1-DOF 铰链（0–150° 用 Revolute 限）|
| 腕 Wrist | 20° | 45° | ±15° | 掌屈/背伸大、桡尺偏小 |
| 髋 Hip | 70° | 45° | ±40° | 前摆大、外展中、旋转受限 |
| 膝 Knee | 0° | 0° | — | 1-DOF 铰链（0–150°，微量 twist 可选）|
| 踝 Ankle | 30° | 25° | ±10° | 跖屈/背屈 + 轻内外翻 |
| 颈 Neck | 40° | 40° | ±60° | 低头/侧倾中、转头大 |
| 腰/脊柱段 Spine | 30° | 30° | ±25° | 每段小角，多段累积成大弯 |

- 肘/膝给 swing=0 退化为铰链（twist 轴即屈伸轴），复用 §26.3 分解无特例分支。
- 多段脊柱把总活动度分摊到 3–5 段，单段小角更稳、整体更自然（对标 UE PhAT 脊柱分段）。

### 26.9 主动↔被动布偶混合与命中反应

被动锥限解决"不穿模"，主动混合解决"有生命感"（对标 Euphoria / PuppetMaster）：

- **混合权重 α（逐骨骼/逐帧）**：`α=0` 全被动倒地、`α=1` 全驱动贴动画；受击瞬间命中区域 `α→0` 吸冲击，之后数帧 `lerp` 回高 α 恢复控制。
- **命中反应**：按冲量大小/方向选择护头、踉跄、后仰等 drive 目标姿态，局部软化（降 `max_torque`）再回收。
- **起身（get-up）**：检测稳定支撑接触 → 匹配最近起身姿态 → `JointDrive` 把 `q_rel` 伺服到动画目标并提高 α，平滑交还动画系统。
- **分层掩码**：上半身主动（护头/抓扶）、下半身被动（倒地/打滑）可独立 α，支撑"半布偶"。
- **接口预留**：physics→anim 的 pose 反馈走集成层（§17）事件/组件，内核只暴露 `q_rel`/`drive`，不内嵌动画逻辑（保持引擎无关）。

### 26.10 数值、分层 LOD 与性能预算

- swing-twist 分解 + 锥投影为 O(1)/关节纯函数；提取角用一次 `atan2`/`asin`（可用多项式近似保确定性），非热路径瓶颈。
- 角约束与点约束同图着色批，无额外同步点；SoA 存 `SwingTwistLimit`，SIMD 批处理多关节。
- GPU：锥限/扭限/软限位为逐关节纯函数，可出 WGSL 孪生并入关节 kernel，CPU golden + 真机 parity（对齐 §7 验证范式）。
- 1000 关节布偶群：锥限额外成本相对点约束 <5% 为待测目标，需基准看板验证，不能写成已有实测结论。

- **布偶 LOD（接 §10 空间 LOD）**：近距全锥限 + drive + 高子步；中距关 drive、仅保锥限、降子步；远距冻结为 kinematic/动画驱动或整岛休眠；切档带滞回防跳变。
- **性能预算（参考量级，单线程 CPU，具体以基准看板为准）**：

| 场景 | 规模 | 档位 | 估算 |
|---|---|---|---|
| 单主角布偶 | 16 关节 | 全锥限 + drive | ~0.05 ms/帧 |
| 群体倒地 | 100 具 ×16 | 仅锥限（无 drive）| ~0.6 ms/帧 |
| 远景群 | 500 具 | LOD 冻结/休眠 | ~0（唤醒才计）|

- GPU 批：锥限/软限位/drive 为逐关节纯函数，布偶群可整批 dispatch，CPU golden + 真机 parity。

### 26.11 易用性

- 目标易用性示意（非当前可直接编译的 API；当前构建入口为 `RagdollBuilder::new` / `HumanoidPreset::builder`）：
```
let mut rag = RagdollBuilder::humanoid(&skeleton);
rag.joint(Hip).swing_twist(deg(45), deg(25), AngleLimit::symmetric(deg(30)));
rag.joint(Elbow).revolute_limit(deg(0), deg(150));
let handle = rag.build(&mut world);          // 被动布偶，零额外配置
handle.drive(Spine, pose_target, max_torque);// 可选：主动维持姿态
```
- 调试可视化：锥 gizmo（椭圆锥面）、twist 弧、当前摆/扭角、违例高亮、drive 目标姿态影子。
- 数据驱动：锥角/软限/摩擦/drive 预算走 DataAsset，热重载调布偶手感（接 §15）。

### 26.12 确定性与网络

- 全部为确定性纯函数（稳定分解、固定投影、有界 impulse），纳入 §18 状态哈希。
- `SwingTwistLimit`/`JointDrive` 进状态序列化（扩展点 4），随 `SnapshotRing` 回滚恢复。
- 无随机态；SLERP/锥投影用确定数值路径，联机 rollback 重放位一致。

### 26.13 里程碑 M13（接 §22）

锥/扭限、软响应、摩擦/drive 及 builder/预设/过滤策略/诊断原语已存在；以下分阶段列的是完整场景验收要求，不因 core 或测试文件存在而转为完整通过。

ECS `EcsRagdoll` 以稳定 part ID 映射到调用方已有的 `RigidBody` 实体，并在固定 Sync 阶段安装 core 约束；它不创建角色刚体/碰撞体，也不负责骨骼资产、动画姿态或自动碰撞体生成。

- 阶段一：swing 椭圆锥限 + twist 限（硬墙）+ 关节摩擦。验收：人形布偶倒地姿态自然、关节不过度扭转/穿模。
- 阶段二：SoftLimit（软墙）+ JointDrive（位姿伺服）。验收：命中反应吸冲击不弹飞、半布偶可维持站姿。
- 阶段三：RagdollBuilder humanoid 预设 + Aggregate 自碰撞屏蔽 + 质量比告警 + GPU 孪生。验收：100 具布偶群 60fps、确定性哈希一致。

#### 26.13.1 已测验收证据（2026-12-28）

下表每个数字都是相应测试每次运行会打印的值（不是估算），门槛一律比实测更松，因此真实
回归会变红、OS 噪声不会。

| 项目 | 实测 | 门槛 | 钉住它的测试 |
|---|---|---|---|
| 人形落地收敛（dt 1/120、4 substeps、10 s） | 末速 0.0081 m/s，地面穿透 1.9342e-3 m | `< 0.05 m/s`、`< 3.0e-3 m` | `joint::ragdoll::scene::tests::a_dropped_humanoid_settles_on_the_ground` |
| 折臂不弹飞（肘 12 rad/s + 腕 −3 m/s，900 步） | 峰值 5.0009046 m/s，末态 0.0056459876 m/s，穿透 0.0014375746 m，自接触 manifold 0 | 峰值 `< 8.0 m/s`、末态 `< 0.15 m/s` | `folding_a_limb_does_not_explode` |
| 越界重叠恢复（合约外 teleport） | 峰值 52.62 m/s → 收回 0.0049441773 m/s 且全程有限 | 峰值 `< 100 m/s`、有限 | `a_forced_deep_overlap_is_absorbed_not_launched` |
| 质量比 | 10/50/100 均有限且末速 0；最大稳定比 200 | 有限、可打印 | `tests/ragdoll_m13.rs::a_two_bone_chain_survives_a_two_hundred_to_one_mass_ratio` |
| 极端冲量 | `1e4 N·s` 打到 `HandLeft` → 峰值 7512.4653 m/s、末速 24.36052 m/s、穿透 0；NaN/∞ 冲量被拒 | 每步 `is_finite`，900 步 | `extreme_impulses_stay_finite_and_are_rejected_above_range` |
| 确定性 | 两次相同运行哈希 `4439864895600184758` | 相等 | `the_world_hash_is_deterministic_across_identical_runs` |
| 快照往返 | 捕获 `5206854011055241548`，续跑 `4777685346964164492` == 恢复后 | 相等 | `a_populated_ragdoll_survives_a_snapshot_round_trip` |
| 位姿伺服 | 保持偏差 0.309039 rad、静息 0.3002 rad/s、释放 0.348053 rad | 释放偏差 > 保持偏差 | `the_posture_servo_holds_a_pose_and_never_fights_the_ragdoll` |
| 群体（dt 1/120、2 substeps） | 6 具 median 6.85–7.32 ms / p99 9.6–33.1 ms；8 具 12.03 / 18.17 ms；32 具 126–132 / 257–474 ms | 6 具 median 进 60fps | `tests/ragdoll_crowd.rs::the_crowd_rung_is_measured_and_32_rigs_are_bounded` |
| 资产拒绝 | 16 类 `RagdollAssetError` 每次拒绝后世界哈希不变 | 哈希不变 | `tests/ragdoll_m13.rs::every_asset_refusal_is_typed_and_leaves_the_world_untouched` |

两条**明确写入限制**而不是缺陷掩盖：

1. **姿态刚性受频率限制**。`PostureServo` 每帧注入 ≤ `effort·dt`，实测 3 Hz 最差局部误差
   0.309 rad（手部下垂最明显）；把频率抬到 6/9 Hz 反而更差（6 Hz 1.0335 rad + 49.4 rad/s
   残余、9 Hz 1.4221 rad），因为高增益过驱轻质远端并自激。要更硬，应提高该关节 effort
   预算或子步数，而不是提频率。该结论写在 `posture.rs` 模块文档里。
2. **群体成本 ~4×/倍**。当前自碰撞是朴素全对管线，故成本随刚体对数增长；墙钟证据只到
   6 具稳定 60fps。100 具 60fps 需要 GPU 群体布偶或宽相剪枝，两者都未验收。

`RagdollScene::spawn` 会**严格**按调用方给的 `root` 反射/落位，不做地面抬升：把 root 放在
地面以下会让布偶生成在平面里，随后穿透恢复把它弹出去——identity 落位实测首发速度
109.7 m/s（更浅的下沉对应 1.269 m/s 量级），这正是早期"永不收敛"的真因，而不是伺服过冲。
需要合法落地请用 `spawn_standing`（它按 `rest_floor()` 抬升，人形 `-1.15 m`）。

---

## 27. 降阶坐标铰接（Reduced-Coordinate Articulation：Featherstone）

> 定位：对标 PhysX Articulation / MuJoCo / Bullet `btMultiBody`。极大质量比、长铰接链（机械臂、起重机、角色强约束链、索道吊舱）在**最大坐标 XPBD** 下可能需要较多子步并有残余关节漂移。降阶坐标用关节自由度作广义坐标，在树内结构性消除关节连接漂移；这不保证碰撞无穿透或任意步长稳定。当前 `reduced/articulation.rs` 已有刚体铰接 core，与同目录软体模态子空间是独立模型，ECS 另有所有权/固定步桥；CPU core/XPBD 自动混合接触及断裂后 ECS 接管已有实现与定向回归，完整生产场景与 GPU 多链验收仍缺。无 AI/ML。

### 27.1 对标与借鉴

| 项目 | 借鉴点 |
|---|---|
| PhysX 5 Articulation | reduced-coordinate + Featherstone ABA；工业级角色/机械臂事实标准 |
| MuJoCo | 最小坐标、顶级稳定与可微；关节空间直接表达限位/驱动，机器人仿真金标准 |
| Bullet `btMultiBody` | 开源 Featherstone 实现范式，接触用冲量投影到广义坐标 |
| DART / RBDL / Pinocchio | 刚体动力学算法库：ABA / CRBA / RNEA 的清晰公式来源 |
| Havok / Chaos | 工业引擎里铰接与最大坐标混合求解的工程取舍 |
| Featherstone 1983 / Mirtich | ABA O(n) 正向动力学与 spatial algebra 的原始出处与清晰推导 |
| Isaac Gym / PhysX GPU articulation | 数千同构铰接体 GPU 批量仿真范式（机器人学习环境事实标准），印证降阶的大规模并行性 |
| Brax / MuJoCo MJX | 可微 + 批量最小坐标仿真，印证广义坐标对控制 / 可微 / 并行的天然友好 |

设计原则：**默认最大坐标、强铰接链可选降阶、接触用 Jacobian 耦合、断裂退化**——不替换主干，只给强铰接子系统一个结构性更稳的档。

### 27.2 现状与差距

- ✅ 已有：最大坐标 XPBD 关节链及子步/warm-start/island 并行；降阶 `Articulation` 的广义状态、spatial algebra、树形 ABA、fixed/floating base、revolute/prismatic/spherical/fixed 关节、限位/马达/阻尼/armature，及 world-owned storage 的固定子步推进。
- ✅ 已有：`prism_physics_ecs::articulation::PrismArticulationPlugin` 的 `ArticulationBinding` authoring、代际映射、输入与 `ArticulationSnapshot` 发布、编辑替换/移除生命周期；core 另有接触冲量响应/写入、断裂停止与重建/最大坐标状态导出原语。
- ✅ 已有：XPBD 固定步通过 `articulation_contact` 对普通刚体和注册的铰接 collider 做混合 broad/narrow phase，并将接触与限位响应耦合进铰接广义速度；固定顺序、回放确定性和限位接触有回归覆盖。
- ✅ 已有：断裂后 core 原子生成最大坐标 body、存活关节与 collider；ECS 将同一 generational body handle 物化为独立实体并接入普通刚体同步、固定步输入/求解/回写和 snapshot。失败保留降阶运行态并重试；生命周期测试覆盖输入、移除、失效、generation 复用和重建清理。
- 已有：handoff 把非零 COM 与完整对称惯量转换为 COM/右手主轴 body frame，并迁移速度、collider 和关节锚点；几何先只读验证、再提交，避免克隆整个 world/shape registry。ECS 物理实体使用 COM frame，独立 authored 子实体保留原 link frame，不能将同一 Transform 同时解释为两种坐标系。
- 已有：有限值重力通过持久的 per-body override 接管，不随后续 world gravity 修改而丢失；非有限值重力仍被拒绝。
- 已有：同一 link/base 的多个 collider attachment 会预验证并合并为真实 compound leaves；逐叶保留 material/self-collision，`body_child_range` 将扁平叶索引映射回原始 attachment。普通/混合接触、软体耦合、CCD 和 leaf-aware queries 消费该策略，而不是用聚合凸包填平几何间隙；超预算或非法几何在提交前拒绝。
- 已有：存活 Revolute/Prismatic 的 scalar motor 以等价的 bounded-PD effort law 接管，在每子步采样一次速度并施加 effort·h，不转写为不同语义的 XPBD 位置马达。scratch 容量跨步复用，solver clone 不共享 scratch；这不表示整个 XPBD solve 无分配。
- 已有：Fixed/Spherical 的 motor 与 enabled limits 在最大坐标侧落地——motor 变为该族自身 chart 上的逐轴 bounded-PD effort（spherical 用角速度矢量 chart，fixed 用位姿 chart），limits 变为 fixed 的逐轴偏差盒或 spherical 的逐分量/锥-扭区间；限位投影产生的位姿修正不会经速度恢复变成动能（`project_limit_velocities` 单侧夹取），drive 目标先夹入限位集合，故驱动器不会与自己的硬限位对抗。
- 已实现：reduced `damping`/`armature` 以与降阶侧同语义的最大坐标策略接管——`JointDesc::joint_damping`（物理粘性系数 c）与 `JointDesc::joint_armature`（转子反射惯量 I_a）。handoff 先逐 link 校验并暂存两组策略、再在提交阶段复制到目标 `JointDesc`，非法值仍由 `InvalidDamping`/`InvalidArmature` 类型化拒绝，存活关节不再有任何"降阶独有参数无法表达"的接管拒绝。最大坐标侧只有标量坐标（Revolute/Prismatic）能承载该策略：`Spherical`/`Fixed` 关节带上 `damping` 时，该 joint 自身得到 `JointDampingFailure::UnsupportedFamily` 并被跳过，同一步内其它关节的阻尼照常求解——单个关节的授权错误不会让整个世界失去阻尼（armature 只在存在标量阻尼行时随之进入该行；`Spherical`/`Fixed` 的逐轴矢量驱动 `prepare_vector` 目前不施加 armature，这是刻意的已知限制，其响应只由 body 惯性决定）。最大坐标侧阻尼按 `(M + h·C) q̇⁺ = M q̇ + h·τ` 隐式求解（`C` 取关节自身的粘性系数，不被 `max_effort` 截断），armature 以 `W' = 1/(1/W + I_a)` 只进入该关节自己的广义逆质量与阻尼矩阵对角，冲量按 `(1 + I_a·W)` 反比分配给 body，不改写 body 的 `MassProperties`，对接触不可见。实测（h=1/60，600 步）：自由衰减速度与动能单调不增、无超调（终点在 f32 下下溢为 0）；1:1000 惯量链总速度 40 → 8.715952（重链 4.348168、轻链 4.367784）全程有限且不增；armature = 3 时饱和驱动响应比 0.2500002（预测 0.25），逐帧阻尼衰减 0.9873534 / 0.9748740 / 0.9625595 / 0.9504077（预测 0.9873534 / 0.9748742 / 0.9625599 / 0.9504080）；阻尼不受 `max_effort` 限制（0.6666630 对精确解 0.6666667，若被上限截断应为 0.9899879）；handoff 接管后 reduced 速度 0.43176925 连续为最大坐标 0.4584145（解析 0.4589575）。剩余：GPU 多链、完整场景及匹配硬件目标性能验收。
- 适用面：长链 + 极大质量比 + 需精确可控（机械臂末端、角色操纵）时降阶坐标显著优于最大坐标。

### 27.3 模型：铰接拓扑

```
Articulation
  links: Vec<ArticulationLink>     // 以根为 0 的树（无环；成环退化为最大坐标 + 闭环约束）
  dof:   广义坐标 q（revolute:1, prismatic:1, spherical:3, fixed:0）
ArticulationLink
  parent: Option<usize>
  joint:  JointKind                // 复用既有关节族语义
  X_tree: SpatialTransform         // 父→子关节帧
  inertia: SpatialInertia (6×6)    // 空间惯性
state: q（广义位置）、q̇（广义速度）
```

### 27.4 Featherstone ABA（Articulated Body Algorithm，O(n)）

三遍扫描（spatial algebra，6D 旋量 `v=(ω,v_lin)`、力 `f=(τ,f_lin)`）：

```
① outward（根→叶）: 传播空间速度 v_i = X_i·v_{parent} + S_i·q̇_i，算速度相关偏置（科氏/离心）c_i
② inward（叶→根）:  聚合关节空间惯性 Iᴬ_i 与偏置力 pᴬ_i：
      Iᴬ_i = I_i + Σ_child  Xᵀ·(Iᴬ − Iᴬ S (SᵀIᴬ S)⁻¹ Sᵀ Iᴬ)·X
      pᴬ_i = p_i + Σ_child  Xᵀ·(pᴬ + Iᴬ c + Iᴬ S (SᵀIᴬ S)⁻¹ (τ − Sᵀ(Iᴬ c + pᴬ)))
③ outward（根→叶）: 解加速度 a_i 与关节加速度 q̈_i = (SᵀIᴬ S)⁻¹ (τ_i − Sᵀ(Iᴬ(X a_parent + c) + pᴬ))
```

- 复杂度 **O(n)**（n=链节数），关节空间小矩阵求逆（1×1~3×3），无全局 n×n 稠密解。
- 积分：半隐式对 `q̈→q̇→q`；关节限位/马达在广义坐标直接 clamp/驱动（天生比最大坐标干净——无需投影回流形）。

### 27.5 与 XPBD 主干耦合

- **接触/外部约束注入**：铰接体当成一个"岛内子系统"，接触冲量 `λ` 经关节 Jacobian 转置映射到广义坐标：`Δq̇ = M_gen⁻¹ Jᵀ λ`，`M_gen⁻¹` 由 ABA 隐含提供（可用 ABA 的"施加测试力求响应"得算子，无需显式构造）。
- **两档策略**：A) 纯降阶链 + 最大坐标接触层耦合（推荐，改动最小）；B) 全广义坐标接触（更稳但实现重）。默认 A。
- **限位/驱动**：swing-twist 锥限（§26）、马达在广义坐标里是对 `q`/`q̇` 的直接范围/目标约束，比最大坐标实现更简单稳定。

### 27.6 优势与取舍

- 优势：**无关节漂移**（约束结构内蕴）、**极大质量比稳定**、**少子步**（省 CPU）、广义坐标便于控制/IK/步态/未来可微分。
- 代价：实现复杂（spatial algebra）、接触需 Jacobian 耦合、不如最大坐标灵活"可断/可装配"。
- **断裂退化**：§24 可断关节/动态装配与降阶**互斥**——断裂或运行时装配触发该链"降解"为最大坐标子图并重划分 island（降阶适合固定拓扑强铰接，装配/破坏走最大坐标）。
- 策略：场景默认最大坐标；对标 `Articulated` 的实体（机械臂、角色主链）才转降阶。

### 27.7 关节空间阻尼与稳定

- **隐式关节阻尼**：对广义速度做隐式衰减 `q̇ ← q̇ / (1 + h·c·W)`（c 为每关节被动阻尼系数、h 步长、`W = J M⁻¹ Jᵀ` 为广义逆质量投影），无条件稳定、不随步长发散；比最大坐标的显式阻尼更不易爆。多体铰链共享刚体时各约束行耦合，`W` 不是对角阵，必须按共享刚体把行合并成一个对称正定块联立求解（Cholesky），逐行独立衰减会低估共享刚体受到的减速。被动阻尼只经 `JointDesc::joint_damping` 一条 API 表达，不受马达 `max_effort` 截断，也不写休眠/静态端点速度。
- **反射惯性 / armature**（对标 MuJoCo `armature`）：在关节空间惯性对角加一项 `SᵀIᴬS + d`，等效电机转子 / 减速箱反射惯性，显著改善大质量比与高增益马达下的数值刚性（抑制高频抖振），是真实机械臂稳定的关键细节。最大坐标侧同一物理量由 `JointDesc::joint_armature` 表达（转子惯量 I_a），只按 `W' = 1/(1/W + I_a)` 修改该关节自己的广义逆质量与阻尼矩阵对角，冲量按 `(1 + I_a·W)` 反比分配，因此不改写任何 body 的质量属性、对接触求解不可见；未设置时 `W' = W`，行为逐位不变。
- **零约束漂移**：铰接约束由广义坐标结构内蕴，无需 Baumgarte / 软化稳定项，省掉最大坐标常见的位置漂移修正及其带来的能量注入。
- **闭环处理**：树形拓扑成环（双臂合抱、四连杆机构）时，用**少量最大坐标闭合约束**（loop-closing constraint）把环打断为树 + 残余约束——环约束走 XPBD 投影，主体仍享 O(n) ABA。
- **奇异性**：spherical 自由度用**四元数广义坐标**（而非欧拉角）表达规避万向锁；q̇ 取机体角速度 3 维，积分走四元数指数映射，长链高速旋转不退化。

### 27.8 性能与预算

- 每链 O(n)、链节数据紧凑数组（cache 友好）；多条独立链并行策略仍需按 Prism 任务调度与稳定归并验证。
- 关节空间小矩阵求逆用固定尺寸（1/3 维）展开，无堆分配；SoA 存 spatial 量。
- GPU：每链一个线程/工作组（链内串行、链间并行），适合大量同构链（如一群角色）；给 CPU golden + parity 预留。

- **降阶 vs 最大坐标（10 连杆、100:1 质量比的待验证对拍目标，非本轮实测）**：

| 维度 | 最大坐标 XPBD | 降阶坐标 Featherstone |
|---|---|---|
| 稳定所需子步 | 8–16 子步仍有残余漂移 | 2–4 子步、零漂移 |
| 关节漂移 | 需投影 / 软化，残留 | 结构内蕴，恒为零 |
| 每链成本 | O(n)（投影迭代常数大） | O(n)（扫描常数小、少子步） |
| 可断 / 运行时装配 | 原生支持 | 需降解为最大坐标子图 |
| 适用 | 默认、破坏 / 装配 / 松耦合 | 固定拓扑、强铰接、长链 |

- 待验假设：强铰接长链可在降阶下用约 1/4 子步达到更低连接漂移；CPU 收益须以同场景、匹配硬件测量，不能由算法复杂度直接推出。可断/装配还需生产退化路由，因此按实体选择档位，而非全局替换。

### 27.9 易用性

- 目标设计：复用 §26 `RagdollBuilder` 并提供降阶编译入口；`.reduced()` 是示意，不是当前已实现的统一 API。现有 core 使用 `ArticulationBuilder`，ECS 使用 `ArticulationBinding`。
- 调试：广义坐标 `q/q̇` 面板、每关节力矩、ABA 残差、与最大坐标并排对拍（同场景双解验证）。
- 默认不开；用户只在"长链 + 大质量比 + 要稳"时一行切换，符合"分层下钻"。

### 27.10 确定性与网络 + 里程碑 M14

- ABA 为确定性数值过程（固定扫描序、固定小矩阵求逆路径），`q/q̇` 进状态哈希与序列化，随 `SnapshotRing` 回滚。
- M14 阶段：① 单链 revolute/prismatic ABA + 广义坐标限位/马达（验收：长机械臂末端精确、零漂移）；② spherical 自由度 + swing-twist 广义锥限（验收：角色主链布偶降阶稳定）；③ 接触 Jacobian 耦合 + 断裂退化 + GPU 多链（验收：极大质量比吊臂抓重物不发散、断裂切回最大坐标无缝）。
- 上述为完整场景验收目标；混合自动接触和断裂后 ECS 接管已有 CPU 定向回归，但不能据此认定 GPU 多链、任意接管配置或完整生产场景已验收。

---

## 28. 布料/壳体撕裂的拓扑级深化（顶点分裂 / 裂纹前沿 / 穿刺）

> 定位：深化 §4 布料。现状 `soft::damage::tearing` 已**工业级实现边级断裂**（张应变 `(len−rest)/rest` 超阈即移除 `DistanceConstraint`，O(edges)、确定性列序、GPU 孪生 `tear_flag`，附 `TearReport`）+ 塑性蠕变（`soft::damage::plasticity`）。本节把它从"移除约束"升级为**改变网格拓扑的真实撕裂**：顶点分裂生成裂口边界、裂纹沿前沿定向扩展、点驱动穿刺、各向异性织物、渲染网格缝合、撕裂后自碰撞/CCD 与 GPU 拓扑变更。无 AI/ML。

### 28.1 对标与借鉴

| 项目 | 借鉴点 |
|---|---|
| Houdini Vellum / Chaos Cloth | 约束断裂 = 从约束图移除失败边（本内核现状已对齐）；Vellum 另有 pop/weld 拓扑操作 |
| UE5 Chaos Destruction (Geometry Collection) | 几何集 + 连通分量拆分的拓扑级破坏范式，可借到布料裂口的连通维护 |
| NVIDIA Cloth / APEX | 可撕裂布料的顶点复制与裂口生成工程经验 |
| 断裂力学（主应力准则） | 裂纹沿**最大主应力垂直方向**扩展，决定分裂面朝向（经典、可解析，无 AI） |
| 影视布料（Marvelous/Qualoth） | 顶点分裂 + 重网格 + UV seam 生成的高保真撕裂流程 |
| O'Brien & Hodgins 1999 | 离散应力张量 + 主应力准则驱动脆性断裂的奠基论文，裂纹法向解析可算 |
| 预撕裂缝（prefractured seam） | 影视 / 游戏常用：沿预设缝预弱化，运行时沿缝裂，成本与美术双可控 |

设计原则：**边断裂保底、顶点分裂进阶、裂纹前沿控成本、拓扑变更确定性**——现状已能"扯坏"，本节让它"扯出口子、沿纹路裂、被尖物穿破"，并保持确定性与 GPU parity。

### 28.2 现状（已落地，勿重做）

- 边级断裂：`tear_flags`/`apply_tearing`（张应变超 `break_strain` 即移除边，列序确定性、保留存活边相对序以稳定图着色）；`tear_flag` 为 CPU/GPU 共享标量核。拓扑级撕裂另以三角膜应力（正交各向异性本构、面积聚合的最大主应力）驱动，避免把约束断裂阈值误当作网格裂纹判据。
- `TearReport{inspected, over_threshold, max_strain}`；`TearingParams` 带 `sanitized()`（NaN/负阈→不撕）。
- 塑性蠕变（rest-length 永久拉长）在 `soft::damage::plasticity`。
- **边级损伤路径的局限**：`apply_tearing` 只删约束、不改网格拓扑，不生成裂口边界，也不负责相邻约束同步、方向控制与穿刺。另有拓扑级撕裂及版本化 payload/core/ECS/render consumer（见 §28.12），不能把边级路径的局限推广到所有 CPU 撕裂实现；GPU 拓扑重排仍未完成。

### 28.3 顶点分裂（Vertex Split）——拓扑撕裂核心

- 当某顶点周围的断裂边构成一条"切割线"，把该顶点**复制为两个**，各自继承切割线一侧的三角形扇区，产生**新边界边 = 真实裂口**。
- 质量按继承面积在两副本间重分配（守恒）；法线/切线按新扇区重算。
- 数据：以半边（half-edge）或顶点↔三角邻接表增量维护；分裂只触碰局部一环邻域，O(deg)。
- **分裂面朝向**：由顶点处**最大主应力方向**定（应力张量特征分解），裂口垂直于最大拉伸方向，物理正确（断裂力学准则，解析可算）。

### 28.4 应力场估计与裂纹驱动（Stress Field）

对标 O'Brien & Hodgins 1999「Graphical Modeling and Animation of Brittle Fracture」的离散应力法，为分裂面朝向与起裂判据提供物理依据（纯解析、无 AI）：

- **单元应力**：每三角形由当前相对静止形状算面内形变梯度 `F`，Green 应变 `E = ½(FᵀF − I)`，经本构 `σ_tri = C : E` 得膜应力张量（2×2）。
- **顶点聚合**：把一环邻接三角的 `σ_tri` 按面积加权聚合到顶点，得顶点应力张量 `σ_v`（对称 2×2）。
- **主应力闭式解**：对 2×2 对称阵做**闭式**特征分解得主应力 `λ₁ ≥ λ₂` 与主方向 `e₁`（无需迭代、天生确定）。裂纹**法向取 e₁**（最大拉伸方向），裂口沿 `e₂` 延展——与 §28.3 分裂面朝向一致。
- **起裂判据**：`λ₁ > σ_break` 起裂；阈值带迟滞（起裂阈 > 止裂阈）避免逐帧开合抖动。
- **各向异性本构**：织物在经纬坐标系给方向性 `C` 与方向性 `σ_break`，顺纱更易裂，天然得到「沿纹路撕」。

### 28.5 裂纹前沿传播（Crack Front）

- 维护"前沿顶点"集合，只在前沿评估/推进，**O(前沿) 而非 O(网格)**，避免全网格扫描。
- 每帧限额推进 ≤N 步（成本上限），沿最大主应力方向择优扩展；阈值加迟滞（hysteresis）避免逐帧抖动开合。
- **各向异性织物**：经纬方向不同韧性 → 用织物坐标系下的方向性阈值张量，裂纹**沿纹理走**（真实布更易顺纱裂）。

### 28.6 穿刺 / 点驱动撕裂（Puncture）

- 尖锐碰撞体（刀刃/箭头/碎片）接触布面 → 接触点局部应力集中超阈 → 从接触点**起裂**并沿运动方向推进前沿。
- 由接触法向/切向冲量估局部应力，复用 §28.3 分裂；demo：刀划布、弹片穿旗、长矛破帐。

### 28.7 约束同步与自碰撞 / CCD 更新

- 分裂/断裂后，**同步**移除/重连受影响的弯曲、面积、tether 约束；图着色**增量**重建（只重排受影响色批，复用现有稳定序约定）。
- 新裂口边界参与**自碰撞**，撕裂口两侧防自穿（接已落地的 cloth self-collision + self-CCD）。
- 增量刷新局部 BVH/网格加速结构，避免全量重建。

### 28.8 渲染网格缝合与撕裂美术

- 物理裂口 → 渲染网格顶点复制 + **UV seam** 生成 + 法线重算，裂缝可见、材质不拉伸。
- 与集成层（§17）事件桥：`TearEvent{ kind: EdgeBreak|VertexSplit|Puncture, position, normal }`，供特效/音频/碎屑挂钩。

- **裂口美术**：锯齿边 vs 平滑切口由材质参数控制；沿裂口生成绒毛 / 拉丝 / 碎屑粒子（接 §17 事件）；双面材质 + 壳厚让裂口有厚度感而非纸片。
- **渐进式表现**：撕裂随前沿推进逐帧延展（非瞬间全开），配合音频（撕布声随前沿速度调制）与形变回弹，提升打击感与真实感。

### 28.9 GPU 拓扑变更

- 难点：GPU 上**动态拓扑**。方案：标记-扫描-重排 compact pass（对齐现有 `tear_flags` GPU 孪生做约束流 compaction）；顶点分裂走**双缓冲 + 原子分配**新顶点/边槽位，帧末 compact。
- 前沿推进在 GPU 上限额并行、确定性归约（固定序原子或分段扫描），保持 CPU golden + 真机 parity（§7 范式）。

### 28.10 性能预算与 LOD

- **成本结构**：撕裂成本 ∝ O(前沿顶点数)，与网格总规模解耦；`max_front_steps` 对每帧前沿推进削峰，避免「一刀全裂」造成帧尖峰。
- **内存**：顶点 / 边采用预分配内存池 + 上限（`max_split_verts`），超限则停止新分裂（降级为边断裂）而非扩容，保证无运行时大分配、内存占用确定。
- **撕裂 LOD**：近景全保真（顶点分裂 + 裂口 + 自碰撞 + 渲染缝合）；中景只分裂、免自碰撞 / 美术碎屑；远景退化为边断裂或整体消隐，省带宽与算力。
- **性能预算（1080p、单件布料参考）**：

| 场景 | 预算 |
|---|---|
| 旗帜 / 幕布随风撕裂（前沿小） | ~0.2 ms |
| 刀划布 / 弹片穿旗（前沿集中推进） | ~0.3 ms |
| 远景 / 背景布料（LOD 退化） | 可忽略 |

### 28.11 数值 / 性能 / 确定性

- 成本 O(前沿 + 受影响一环)，非 O(网格)；每帧撕裂步数设硬上限，avoid 尖峰。
- **确定性**：分裂按稳定 index 序执行，主应力特征分解走确定数值路径；状态哈希含**拓扑版本号**（顶点/边计数 + 内容）。
- **rollback**：拓扑快照（顶点/边版本 + 增量）随 `SnapshotRing`；回滚恢复撕裂前拓扑，联机位一致。

### 28.12 易用性 + 里程碑 M15

- 一个开关升级：`TopologyTearingConfig{ break_stress, material, propagation_ratio, max_initiation_edges, max_front_steps, max_split_vertices, anisotropy_gain }`；预设旗帜/帐篷/衣物/皮肉韧性。边级 `TearingParams::break_strain` 仍属于 XPBD 约束损伤，两者不共享错误的量纲。
- 调试可视化：前沿高亮、主应力方向、裂口边界、每帧撕裂步数看板。
- M15 阶段：① 顶点分裂 + 裂口边界 + 约束同步（验收：拉扯撕开真实口子、渲染可见）；② 裂纹前沿 + 各向异性 + 穿刺（验收：刀划布沿纹路裂、弹片穿旗）；③ 自碰撞/CCD 更新 + 渲染缝合 + GPU 拓扑变更 parity（验收：撕裂口不自穿、GPU/CPU 哈希一致）。

当前编码证据覆盖版本化完整 payload、core 原子 consumer、
`prism_physics_ecs::M15TopologyBridgePlugin` 的生命周期注册/失败重试，以及
render-app adapter 将拓扑快照转换为 indexed native `Mesh`，由 render owner
提交到 `Assets<Mesh>`、`SceneRegistry` 与 draw queue；定向集成测试覆盖提交、
绘制注册和移除。该 Null 后端测试不证明真机画面或完整场景撕裂效果，也不等于
GPU compact/reorder、生产 CCD/BVH consumer 或 CPU/GPU parity 已完成。

---

## 29. 术语表

| 术语 | 含义 |
|---|---|
| XPBD | Extended Position-Based Dynamics，扩展位置动力学，本引擎主求解器 |
| VBD | Vertex Block Descent，SIGGRAPH 2024 提出的顶点块下降求解器 |
| MPM | Material Point Method，物质点法，用于沙/雪/泥等连续介质 |
| FLIP/APIC | 流体求解方法，比 PBF 数值耗散更低 |
| DOD | Data-Oriented Design，数据导向设计 |
| SoA | Structure of Arrays，数组结构布局，利于 SIMD/并行 |
| Compliance | 柔度，与 stiffness 互为倒数，XPBD 中稳定的材料软硬度参数 |
| Substepping | 子步，将单帧拆为多个小步以提高稳定性与刚度 |
| Island | 岛，相互约束连接的物体分组，并行/休眠/时间操控的作用域 |
| Broad/Narrow-phase | 碰撞粗筛/精筛阶段 |
| GJK/EPA | 凸体碰撞检测与穿透深度算法 |
| SDF | Signed Distance Field，有符号距离场 |
| CCD | Continuous Collision Detection，连续碰撞检测，防高速穿透 |
| Warm-start | 热启动，复用上帧解加速本帧收敛 |
| Rollback | 回滚，联机预测和解机制 |
| Bake/Playback | 离线烘焙/回放，预计算仿真结果供运行时零成本播放 |
| Headless | 无渲染窗口的批量运行模式 |
| AssemblyGraph | 装配图，运行时可逆的刚体连接关系图，连通分量对应一个复合体 |
| CompoundBody | 复合刚体，由一个连通分量烘焙成的单一刚体（合并质量/质心/惯性 + 聚合碰撞体） |
| BreakLimit | 关节断裂阈值（最大力/力矩，可选疲劳塑性） |
| Aggregate | 聚合体，屏蔽内部零件自碰撞并以单代理参与 broad-phase 的优化（借鉴 PhysX） |
| GrabDrive | 柔性抓取驱动约束，把刚体经柔度+冲量钳制拉向运动学手点 |
| AttachPoint | 吸附锚点，随几何资源烘焙的位置+法线特征，用于规整拼接 |
| AeroSurface | 气动面元，随刚体刚性移动的升/阻力作用面（含攻角曲线 + 失速） |
| AeroCurve | 攻角→(Cl,Cd) 升阻曲线（薄翼解析/查表 + 失速平滑） |
| Thruster | 推进部件（风扇/螺旋桨/喷气），含反扭矩与滑流 |
| Buoyancy | 浮力（空气/水），解析或流体耦合，浮心扶正 |
| AddedMass | 附加质量，稠密流体中加速物体的等效附加惯性 |
| WindField3D | 可采样空间风场（基风/阵风/上升气流/涡/curl 湍流/滑流叠加） |
| Magnus | 马格努斯效应，旋转体侧向升力 |
| AeroLod | 气动保真度分层（L0 解析 / L1 面元 / L2 场耦合） |
| SwingTwistLimit | 球关节 swing-twist 分解锥限：椭圆摆动锥 + 扭转限 + 软限位 + 关节摩擦 |
| SoftLimit | 软限位，超限区段用非零柔度+阻尼+恢复形成渐进软墙，吸冲击不弹飞 |
| JointDrive | 关节位姿伺服，驱动相对姿态至目标（主动布偶/受击反应），力矩预算限幅 |
| RagdollBuilder | 布偶装配器，由骨骼批量生成 body+collider+球关节(+锥限)，含 humanoid 预设 |
| Articulation | 降阶（广义/最小）坐标铰接体，以关节自由度为状态的刚体树 |
| Featherstone/ABA | Articulated Body Algorithm，O(n) 正向铰接动力学三遍扫描 |
| 广义坐标 q/q̇ | 铰接体的关节空间位置/速度，降阶求解的状态量 |
| VertexSplit | 顶点分裂，撕裂时复制顶点生成裂口边界，改变网格拓扑 |
| CrackFront | 裂纹前沿，只在前沿按主应力方向定向扩展，O(前沿) 控成本 |
| TearEvent | 撕裂事件（边断/顶点分裂/穿刺），桥接渲染/特效/音频 |
| 人形锥角预设 | 肩/肘/腕/髋/膝/踝/颈/脊的解剖摆幅表，开箱即得合理布偶限位 |
| PoweredRagdoll | 主动布偶：临界阻尼 PD 伺服跟踪动画姿态，α 混合主动/被动 |
| 反射惯性 / armature | 关节空间惯性对角附加项，等效电机转子惯性，稳定高增益马达 |
| 应力张量 / 主应力 | 顶点膜应力 σ_v（对称 2×2），特征分解得主应力与裂纹法向 |

---

## 当前验证记录（2026-10-22）

本规格 v0.7 不含 AI/ML 内容。已实现的内核与跨层桥以各节“现状”及 §22 路线图为准；不能把设计 API、测试文件存在或历史测试数当作当前完整系统的验收证据。

### 2026-12-28 复核（本轮收尾后的实际计数）

`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0`、`--offline`、`CARGO_BUILD_JOBS=2`，8 核机器、`target/` 与其他会话共享（因此这些是**争用机器上的计数**，不是基准机器的绝对性能证据）：

| 包 / 测试选择 | 结果 | 说明 |
|---|---|---|
| `prism_physics_core --lib`（默认 features） | 2797 通过 | 含本轮新增的限位投影、被动关节阻尼、气动 `AeroScene`、装配成员 sensor/气动聚合与 hardening 对抗用例 |
| `prism_physics_core --tests`（默认 features） | 3216 通过 / 56 目标 | |
| `prism_physics_core --tests --features parallel` | 3283 通过 / 64 目标 | 并行位一致只在打开 `parallel` 时被验证：默认 features 下 `parallel_narrow_phase` 比较的是 serial 对 serial，`nm` 中 0 个并行符号 |
| `prism_physics_geometry --tests` | 229 通过 | 含 GJK 距离查询零分配回归 3 项 |
| `prism_physics_ecs --tests` | 247 通过 / 24 目标 | 含装配可断连接、抓取、气动批式与调度顺序钉 |
| `prism_physics_gpu --lib` | 1064 通过 | |
| `prism_physics_gpu` 全部 125 个 `--test` 目标 | 508 通过 / 0 失败 / 1 ignored | `resident_rigid_bench` 设计上 `#[ignore]`；Metal adapter 真跑 |
| `cargo clippy --all-targets`（`prism_physics_core`、`prism_physics_gpu`） | 0 error | 本轮修掉 `bone.friction == bone.friction` 自比较与 `1.414_213_6` 近似常量两处曾阻塞全 crate 的 lint |

未验证项（不得当作已通过）：release 模式基准、真机画面/渲染 fence、全求解器 GPU parity、Windows/Linux adapter 行为、真实 adapter reset 下的端到端恢复（设备丢失本身已可复现，见下）。

设备丢失已被 typed 化：`prism_physics_gpu::GpuFault{DeviceLost|OutOfMemory|Internal, stage}` 首次故障即锁存（`Arc<OnceLock<GpuFault>>`，先到者胜，故报出的是真正坏掉设备的那个 stage，而不是最晚发现它的调用），`GpuContext::{fault,latch_fault,try_wait,try_poll}`、`buffer::try_read_back`、`GpuScan::{try_exclusive_scan,try_compact}`、`GpuResidentRigidWorld::{step,read_bodies,try_poll_metrics}`、`MpmRuntime::{try_advance,snapshot}`、`field` 采样读回都返回 typed error；锁存后世界拒绝继续步进，恢复方式是丢掉并用 CPU 权威状态重建，不做原地重建。之所以只能用 `map_async` 回调判定、而不能用 `wgpu::PollError`，是因为 wgpu 30 的 `PollError` 只有 `Timeout`/`WrongSubmissionIndex`，故 poll 失败一律报 `Internal` 而**不**冒充 `DeviceLost`。契约由 `pkg/prism_physics_gpu/tests/device_loss.rs` 在真 Metal adapter 上用测试钩子锁存故障来证明（首次与后续调用都返回同一 fault、健康路径逐字节读回不受影响）。仍会 panic 的只剩「调用方本来也无从补救」的包装层（`read_back`、`exclusive_scan`/`compact`、`poll_metrics`、`MpmRuntime::advance`），其 panic 文本就是锁存 fault 的 `Display`；`mpm/gpu/solver.rs` 内部的最深等待仍未感知 fault（要改它的签名）。

### 未发布期的兼容性审计（2026-12-29）

本引擎尚未发布，因此任何「为了不破坏既有用户而保留」的脚手架都应被视为负债而不是资产。审计结论：**没有这种脚手架**。

- `#[deprecated]` 项：7 个物理 crate 的 `src/` 中 0 个。没有任何函数、类型或字段靠 `#[deprecated]` 并存。
- 兼容模块 / 转发层 / 旧别名（`legacy`、`compat`、`*_v1`、`*_v2`、`*_old`、`shim` 命名的模块、`pub use` 转发、保留旧默认值）：0 个。
- 上述关键词在源码里共 60 处命中，逐条看过，全部是**描述历史演进的注释**：例如 `pkg/prism_physics_core/src/soft/topology.rs:3` 的 "The legacy damage pass removes stretch constraints"（说明撕裂前旧流程与 `TearableMesh` 的分工）、`src/joint/desc.rs:42/84` 的 "legacy `Motor`"（说明该字段不支持旧式电机）、`src/soft/rigid_coupling/driver.rs:149` 的 "single-leaf legacy"（说明父级序列化的分工）、`src/solver/xpbd/bounded_pd.rs:37` 的 "legacy family motors"（说明被动阻尼与主动电机的解耦）。它们描述的是**曾经存在、现已不存在**的路径，不是保留的代码。因此本轮没有删除项，也没把注释当成 API 证据。
- 本轮顺手把「当前的设计被写成兼容妥协」的两处注释改掉（`pkg/prism_physics_core/src/driver/mod.rs` 的 `&self` 接收者、`src/collide/primitives.rs` 的单流形入口）：驱动器是长活句柄、单流形入口给最深子流形，都各有理由，不是为了兼容某个旧版本。
- crate 根 lint：现在 7 个物理 crate 全部在 `lib.rs` 顶部声明 `#![forbid(unsafe_code)]`（本轮补上此前缺的 `prism_physics_ecs`）；全部 `src/` 中 `unsafe` 块/`unsafe fn`/`unsafe impl` 0 个，`unsafe` 相关的唯一可疑对象是 `bytemuck` 派生的 `Pod`/`Zeroable` 实现——该派生不触发本 lint（GPU crate 早已在 `forbid` 下使用它，可作证据）。

本轮提交前验证（`--offline -j 1`，debug 信息与 incremental 关闭）：

| 包 / 测试选择 | 结果 | 验证范围 |
|---|---|---|
| `prism_physics_core --features parallel --lib --tests` | 2760 单元 + 339 集成通过 | core 全量默认测试目标及 parallel 路径（45 个集成测试目标）；含 packed 分岛/批处理位一致与分配回归、接管独立衰减和物理阻尼不等价的原子拒绝回归、多 attachment 逐叶策略、非零 COM / 完整惯量、碰撞排除、旋转根位姿 CCD、定时回放、bounded-PD、装配图/施力原子事务、多装配体断裂结算与失败重试回归；不包含此后新增的内部装配应力实现 |
| `prism_physics_core --features parallel --test assembly_member_stress` | 18 通过 | 当前工作区的真实成员力/力矩 → 禁用内部焊点反力 → XPBD/外部 backend 断裂边界定向回归；包含完整惯量、选择性断边、疲劳、失败精确重试与快照。不是新增实现后的 core 全量重跑，也不覆盖自动碰撞载荷追踪或自动存活分量重烘焙 |
| `prism_physics_ecs --lib --tests`，`PRISM_REQUIRE_GPU=1` | 16 单元 + 108 集成通过 | 固定步生命周期、接管回滚/退休、多碰撞体所有权及编辑/移除/重试、装配、布偶、MPM 与 6 项真实 GPU field runtime 测试 |
| `prism_physics_gpu --lib field::`，`PRISM_REQUIRE_GPU=1` | 24 通过 | GPU 场采样、批次/预算/设备身份、workspace 复用、初始化及提交/读回错误作用域和失败后恢复；不是全包 GPU parity 验收 |
| `prism_physics_gpu --test mpm_surface_publication`，`PRISM_REQUIRE_GPU=1` | 7 通过，0 ignored | 4 项真实 GPU 发布测试及 3 项 CPU/ABI/preflight 测试；覆盖 CPU 几何对拍、拓扑绕序、lease 容量/不可变性、空/非法/溢出、设备身份及坐标精度。不是 ECS/渲染链路、规模性能或全包 parity 验收 |
| `prism_physics_ecs --test mpm_resident_surface`，`PRISM_REQUIRE_GPU=1` | 15 通过，0 ignored | 11 项真实 GPU 及 4 项 CPU 生命周期回归；覆盖 resident-only/readback、同来源重试、host/authoring epoch、旧 lease、observer 原地/跨实体修改、portable/native 来源一致性及 NaN 配置隔离。不证明 renderer 完成 fence、真机画面、规模性能或 ECS 全量回归 |

**2026-12-29 复核（本轮收尾）**：`prism_physics_core --tests` **3273 通过 / 65 目标**，`--features parallel` **3290 通过 / 65 目标**（新增 `tests/articulation_passive_policies.rs` 长程阻尼/armature/接管测试）；`prism_physics_geometry --tests` **229 通过**；`prism_physics_ecs --tests` **247 通过**（24 目标）；`prism_physics_gpu --lib` **1076 通过**；resident 目标逐项：`rigid::resident` 单测 28、`resident_rigid_smoke` 5、`resident_rigid_validation` 18、`resident_rigid_motion` 2、`resident_rigid_parity` 2、`resident_rigid_box_manifold_parity` 6、`resident_rigid_box_stability` 2、`resident_rigid_capsule_parity` 6，全部 0 failed。`cargo clippy --all-targets` 在 core 与 gpu 两个 crate 均 0 error（余下是未改行上的既有风格告警）。10k resident 基准（Apple M2、含设备 poll、争用机器）：静止 mean 18.131 / P50 17.575 / P99 21.445 ms（motion gate 生效时 `skipped == 1`、`pairs == 0`），全醒 mean 26.969 / P50 26.955 / P95 28.757 / P99 32.689 ms。这些数字说明**内核与 device-resident 路径**自洽且可复现，不证明完整场景 Demo、真机画面、渲染零拷贝链路或目标帧率验收。

**2026-12-31 复核（resident 关节）**：`prism_physics_gpu --lib` **1088 通过**（新增 12 个关节布局/验证/打包单测）；`resident_rigid_joint_motion` 2 通过、`resident_rigid_joint_bench` 1 ignored（按设计）；既有 resident 目标不回归：`resident_rigid_smoke` 5、`resident_rigid_validation` 18、`resident_rigid_parity` 2、`resident_rigid_box_manifold_parity` 6、`resident_rigid_box_stability` 2、`resident_rigid_capsule_parity` 6，全部 0 failed。关节 parity 与代价数字见 §22 的 M9 行；限位/马达的确定性由「两次运行 `f32::to_bits` 逐位相同」钉住。

**2026-12-31 复核（关节 gate / restitution / 布偶）**：`prism_physics_gpu --lib` **1088 通过**；`resident_rigid_joint_parity` **7**、`resident_rigid_joint_motion` 3（+1 ignored）、`resident_rigid_ragdoll` **2**（+1 ignored，ignored 的是只打印不断言的配置扫描）、`resident_rigid_restitution` 1（+1 ignored）、`resident_rigid_joint_sleep` **4**，全部 0 failed；`resident_rigid_ragdoll` 的 ignored 由 1 变 2（新增的是 2400 帧入睡测量，默认测试预算装不下，通过数不变）。修复了关节行表只按单侧分配的缺陷后，布偶在默认 4 子步下 anchor 保持 0.130 m（阈值 0.25）、最差位移 1.595 m（阈值 3）、末速 0.154 m/s、600 帧零 host sync、两次运行逐位相同。仍未解决的是「带关节的布偶没有静止态」与硬着陆瞬态，见 M9 行。

**2026-12-31 复核（运行时关节与阻尼）**：`prism_physics_gpu --lib` **1088 通过**；`resident_rigid_joint_runtime` **8**、`resident_rigid_joint_damping` **10**、`resident_rigid_joint_sleep` 4、`resident_rigid_joint_motion` 3（+1 ignored）、`resident_rigid_ragdoll` 2（+3 ignored，都是只打印或长程测量）、`resident_rigid_joint_parity` 7，全部 0 failed；消费者 crate `prism_world_physics_bridge` 246、`prism_world_physics_cell_runtime` 79、`prism_audio_physics` 61 全绿。注意：`resident_rigid_ragdoll` 的入睡帧数记录已由 1894 更正为 **2168**（同一 trace 在 HEAD 逐位复现，旧值是过期数据）。同样地，这些数字不证明完整布偶场景、真机画面或零拷贝渲染链路。

**2026-12-31 release 模式复核（这一轮拿掉了 debug profile 的污染）**：此前所有毫秒数都来自 `CARGO_PROFILE_DEV_DEBUG=0` 的 debug 构建，P50/P99 因此被绑在未优化的代码骨架上，不能用来验收帧预算。这次用 `cargo bench`（bench profile）与 `cargo test --release` 重测同一台 Apple M2、同一物理世界（独立 1 万刚体场：1 个静态平面 + 1 万个动态盒）：

| 场景 | 路径 | mean | P50 | P95 | P99 | 超 16.667 ms 帧 |
|---|---|---|---|---|---|---|
| 全醒 | CPU XPBD（`--features parallel`） | 16.419 ms | **15.087 ms** | 25.718 ms | 35.788 ms | 48/180 |
| 全睡 | CPU XPBD | 0.372 ms | **0.372 ms** | 0.404 ms | 0.584 ms | 0/180 |
| 全醒 | GPU resident | 17.092 ms | **16.286 ms** | **18.446 ms** | 49.072 ms | 未上报 |
| 全睡（motion gate 关闭宽相） | GPU resident | 5.829 ms | **5.538 ms** | 9.816 ms | 16.739 ms | 未上报 |

读法必须诚实：release 下**两条路径的 P50 都进了 16.667 ms**（CPU 15.087、GPU 16.286），这是此前 debug 数字无法给出的结论；但 CPU 仍有 48/180 帧超预算、GPU 的 P99 冲到 49.072 ms，所以「稳定 60 fps」仍不成立。GPU 的优势在 P95（18.446 vs 25.718，尾部更紧）但存在更长的离群；CPU 的优势在 P50 与无设备往返。全睡场景 CPU（0.372 ms）远胜 GPU（5.538 ms），因为 GPU 每帧仍要编码并提交固定的一串 pass，而 CPU 睡眠路径可以直接早退——这也正是 motion gate 的价值（把 GPU 睡眠从 17.6 ms 拉到 5.5 ms）与它的极限（结构性每帧成本还在）。

上述测试不证明完整 workspace、全求解器 GPU parity、真机画面或目标性能通过。匹配硬件 P50/P95/P99、广泛 GPU 覆盖与完整场景仍须分别验收。接管的非零 COM / 完整惯量已实现；剩余拒绝策略以 §27.2 为准，不再笼统列为“不支持任意质量属性”。
