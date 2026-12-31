# Prism Animation 1.0 —— 顶级次世代 AAA 动画引擎设计规格

> **文档地位**：本文档是 Prism 动画子系统的唯一权威规格。它**破坏性取代** v0.1（2026-10-10，515 行、纯概念版）。其它文档中「动画见 `prism_animation_engine_design_zh.md`」的引用，一律以本版章节号为准。
>
> **适用范围**：`prism_anim_*` crate 家族（见 §24），不含 UI 动画（`prism_ui_anim`）、不含编辑器时间轴（`prism_editor_timeline`），但定义与二者的合流契约（§4.3、§9.4）。
>
> **路线声明**：经典数值动画为默认主干（确定性、可预算、可维护），学习式模块（Learned Motion Matching / 神经压缩 / 神经形变）作为**可选后端**接入，不进入默认构建，也不进入权威状态（§21.4）。

- 版本：1.0（可执行设计，取代 v0.1）
- 规模：33 章 / 1,548 行 / 72 条编号需求（SAF 16、PERF 12、REL 12、FX 10、MAINT 12、EXT 10）/ 30 条不变量 / 8 道门禁 / 10 个实施阶段（E0–E9）
- 日期：2026-12-31
- 目标：顶级次世代 AAA（主机/PC 3A 级 + 移动高端档），而非「功能最全的清单」
- 状态标注：`D` = 设计目标（E0 基准后锁定为硬门禁）；`P` = 暂定值（需标定）；`M` = 强制要求（Must）；`S` = 应当（Should，可豁免但需记录理由）
- 关键依赖（全部为 `pkg/` 原生 crate）：`prism_ecs`（数据导向 ECS）、`prism_time`（固定 tick / Virtual 时钟 / 有理步长）、`prism_tasks`（fiber job graph）、`prism_math`（glam、对偶数）、`prism_transform`、`prism_asset`（Profile 资产/热重载）、`prism_app`（调度/插件）、`prism_diagnostic`（计数/trace）、`prism_physics_core`（Raycast/Sweep/BVH）、`prism_reflect`（反射/序列化）

---

## 目录

0. 文档状态与破坏性变更
1. 目标、口径与验收分级
2. 设计铁律（八条，逐条可检查）
3. 架构与帧内八相位
4. 时间基：与 `prism_time`、`prism_editor_timeline` 合流
5. 数据模型 L0
6. 求值内核 L1
7. 过渡：惯性化的完整数学
8. 图与节点 L2
9. 程序化修正与查询契约
10. 形变、二次运动与物理耦合
11. 面部
12. GPU、群体与 LOD
13. 压缩
14. 重定向
15. 网络、确定性与回放
16. 安全（SAF）
17. 性能（PERF）
18. 可靠性（REL）
19. 效果（FX）
20. 易维护（MAINT）
21. 易拓展（EXT）
22. 工具链与授权
23. ECS / App 集成
24. Crate 布局与命名
25. 质量门禁与验收矩阵
26. 路线图
27. 风险登记册
28. 明确不做
29. 扩展点清单
30. 不变量清单
31. 与 v0.1 的破坏性差异
32. 术语表

---

## 0. 文档状态与破坏性变更

### 0.1 为什么整篇重写

v0.1 的问题不是「章节不够」，而是三处结构性缺口让它在工程上不可执行：真实依赖 pose 的查询被塞进 Update 相（物理上不成立）；惯性化所需的速度没有数据来源（`PoseHistory` 缺失）；跨端 bit 级确定性在 f32 + 可变宽 SIMD 管线上不可能兑现。同时它遗漏了在 2026 年决定「顶级」的四件事：GPU 群体路径、面部与形变、与既有布料/发丝/物理的驱动契约、工具链迭代速度。

本版不修补，直接重建骨架，并在 §31 逐条列出被删除/降级/改写的旧结论。

### 0.2 冻结范围

| 项 | 本版决定 |
|---|---|
| crate 命名 | `prism_anim_*`（对齐 `prism_*` 家族与 `prism_engine_component_gap_zh.md` 的 `prism_anim_runtime` 期待）；不再叫 `bevy_animation` |
| 与上游 Bevy 关系 | `prism_anim_compat` 单向桥接旧 `AnimationPlayer/AnimationGraph`，**不改造**上游 5,482 行；上游升级不阻塞本系统 |
| ML 推理 | 不在默认构建、不进入 `Evaluate` 相、不影响权威状态；仅作可选后端（§21.4） |
| 编辑器 | 本规格只定义「被编辑器消费的数据契约」与工具需求（§22）；编辑器 UI 实现属 `prism_editor_*` |

---

## 1. 目标、口径与验收分级

### 1.1 目标场景（验收锚点，M）

没有可玩场景的「顶级」不成立。本规格以**单一验收场景 A0** 倒推所有数字：

> A0 「街区分镜」：1 个可操作主角 + 48 个 NPC（含 8 个近景对话 NPC）+ 2 套布料服装 + 4 缕发丝 + 1 个过场序列；同一画面内 6 具尸体/布娃娃；目标 60 fps。

A0 不达标则任何 Phase 不得标记完成。

### 1.2 平台档位

| 档 | 代表硬件 | 分辨率/帧率 |
|---|---|---|
| T0 | RTX 3060 / Apple M2 Pro | 1080p60（上限 144） |
| T1 | PS5 / XSX 级 | 4K60 或 1080p120 |
| T2 | A17 Pro / 8Gen2 级移动 | 1080p30 |
| T3 | 入门移动 | 720p30 |

### 1.3 验收分级（全部需求条目沿用）

- **M（Must）**：不满足则 Phase 不可交付；对应门禁见 §25。
- **S（Should）**：可豁免，但必须在 `docs/prism_engineering_debt_zh.md` 登记原因与复核日期。
- **D（Design target）**：数值目标，E0 基准后 ±30% 内可协商，超出需 RFC。
- **P（Provisional）**：暂定，E0 后重写。

### 1.4 顶级的三条判据（不接受其它定义）

1. **观感**：身体 + 面部 + 布料/发丝/接触三者同时成立，缺一露馅（§19 给出可测代理指标）。
2. **预算**：在 T0–T3 全部档位达成 §17 的 CPU/GPU/内存预算，且降级路径可验证。
3. **迭代速度**：作者改一版动作 ≤ 3 次操作、≤ 2 秒看到结果；内容管线不依赖程序员（§22.4）。

---

## 2. 设计铁律（八条，逐条可检查）

每条都有反例与检查手段，违反即视为设计缺陷，不是「实现细节」。

| # | 铁律 | 反例（禁止） | 检查手段 |
|---|---|---|---|
| L1 | **表现与权威分离** | GPU/布料/发丝结果回写 gameplay 状态 | 权威状态图只含 CPU 相 P1–P4；P5–P6 输出标注 `visual_only` |
| L2 | **单一时间基** | 混用 `Time::delta`、`Instant::now()`、动画内部 float 累加 | `Evaluate` 相类型系统上不提供墙钟；grep `Instant`/`elapsed` 零命中 |
| L3 | **两相纯化** | `Evaluate` 读 ECS、分配堆、加锁、写日志、panic | 纯函数签名 + 分配计数断言 + `#![forbid(unsafe_code)]` |
| L4 | **查询与求值分离** | IK 内部现场 raycast | 指令流中无查询指令；查询只能来自 `QueryRequest` 批（§9.3） |
| L5 | **有界一切** | 资产决定循环次数/内存/指令数 | 全部上限表（§5.6、§16.2）+ 恶意资产测试集 |
| L6 | **失败降级不停帧** | 解码失败 `panic!`/`unwrap` | 降级阶梯（§18.4）+ 故障注入测试 |
| L7 | **默认即质量** | 惯性化、相位同步、接触修正需手动开启 | 默认配置即 A0 观感；关闭必须显式 |
| L8 | **可测即设计** | 文档写「性能达标」而无数字 | 每条需求有 ID、测试类型、门禁编号（§25） |

### 2.1 由铁律导出的编码约束

- 运行时核心 crate：`#![forbid(unsafe_code)]`、`#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]`（测试与 `#[cfg(debug_assertions)]` 除外）。
- `Evaluate` 相内禁止 `format!`、`HashMap`、`RwLock`、`Arc::clone`（引用计数会跨线程争用）；调试信息走预分配 ring buffer。
- 所有「时间」通过参数注入：`fn evaluate(&self, plan: &Plan, clock: AnimClock, out: &mut PoseSet)`。
- 所有对外句柄为 generational index（`u32` + 世代），禁止裸指针与 `usize` 索引跨帧持有。

---

## 3. 架构与帧内八相位

### 3.1 分层

```
L5 工具与授权   资产格式/热重载/图编辑器/重定向器/MM 构建器/Rewind/Insights
L4 门面 API     Animator · AnimParams(黑板) · 一行式兼容门面 · 蒙太奇
L3 图与节点     [base] Clip·StateMachine·BlendSpace·Layer·Additive·Mirror·SyncGroup·Chooser
                [post] TwoBoneIK·FABRIK·LookAt·FootContact·MotionWarp·AimOffset·SecondaryBridge
L2 求值内核     PlanTemplate+Patch · 指令流 · PoseArena · PoseHistory · 惯性化 · 预算调度
L1 数据基元     Skeleton(SoA) · Clip · CompressedClip · BlendShapeSet · Mask · RefPose · SyncMarker
L0 平台底座     prism_ecs · prism_time · prism_tasks · prism_math · prism_asset · prism_physics_core
```

### 3.2 帧内八相位（本版最重要的结构决定）

```
P0 逻辑      游戏线程   写 AnimParams、触发蒙太奇、发布目标（look-at/gaze/warp target）
P1 Update    游戏线程   状态机转移、时间推进、权重/相位、零权重剪枝、生成 QueryRequest、填 Patch
P2 Query     并行      执行有界几何查询（射线/扫掠/点采样），写回 QueryResult
P3 Evaluate  并行纯函数 执行指令流：Sample→Blend→Inertialize→Post(纯数学)，产出 LocalPose
P4 Resolve   游戏线程   Local→Model、root motion 提交、写 LocalTransform、产出 BonePalette
P5 Deform    GPU       蒙皮 + 形变（morph/deformer），只写渲染资源
P6 Simulate  混合      布料/发丝/布娃娃以 P4 的 palette 为驱动求解；不回写权威状态
P7 Present   渲染      提取
```

**为什么必须有 P2 独立成相**：v0.1 把查询塞进 P1，但落地脚高度依赖混合后的脚位置——那是 P3 的产物。本版把「接触时序」交给**作者标记**（`ContactMarker`，权威），把「几何高度修正」交给 P2，允许一帧延迟并以 `PoseHistory` 插值补偿（§9.3）。这样 P2 只需少量有界射线，不必二次求值，代价可控且可测。

**为什么 P4 与 P3 分开**：`Local→Model` 需要整棵树（含被 IK 改写的链），而 root motion 提交会与 `prism_character_controller` 的胶囊体解算交叠；把「纯数学」与「写世界状态」切开，才能保证 P3 可并行、可回放、可 bit 级复现。

### 3.3 相位间的数据契约（M）

| 边 | 载体 | 规则 |
|---|---|---|
| P1→P2 | `QueryBatch`（上限 64/角色） | 只声明，不执行；越界即编译期拒绝 |
| P2→P3 | `QuerySlot`（定长，含有效性位） | 查询失败=无效槽；post 节点读到无效槽必须退化为 alpha=0 |
| P3→P4 | `LocalPose`（SoA，槽位复用） | P3 结束后槽位只读 |
| P4→P5 | `BonePalette`（f32x4x3 或对偶四元数） | 上传前做索引重映射与越界钳制（§16.1，SAF-07） |
| P4→P6 | `AnimDrive`（骨骼目标 + 权重 + 掩码） | 布料/发丝只读；被接管的骨骼在 P4 输出中标记 `driven_by_sim` |
| P6→P7 | 顶点/粒子缓冲 | 不回写 P4 的输出 |

### 3.4 并行模型

- 跨角色并行：`prism_tasks` job graph，一角色一 job；批大小自适应（≥8 角色才拆，避免调度开销）。
- 单角色内：采样按轨道分块（≥4 块），混合按关节分块（4-wide SIMD）。
- `P2` 与 `P3` 之间存在依赖（一角色内），但**角色之间无序**；调度器按「角色 id 哈希」分片避免伪共享。
- 禁止在 P1/P4 内做重活：P1 目标 ≤ 0.35 ms（T0，A0 场景），P4 ≤ 0.25 ms。

---

## 4. 时间基：与 `prism_time`、`prism_editor_timeline` 合流

### 4.1 唯一权威：整数 tick + 有理相位（M）

```rust
/// 全部动画时间的唯一表示。f32 只出现在"窄化给 SIMD"的最后一步。
pub struct AnimTime {
    pub tick: u64,          // 以 clip 自有的 ticks_per_second 计
    pub num: u32,           // 亚 tick 相位分子（< den）
    pub den: u32,           // 亚 tick 相位分母（保持有理，避免漂移）
}

pub struct ClipTimebase {
    pub ticks_per_second: u32,   // 允许 30/48/60/120/240/96000；与资产采样率无关
    pub duration_ticks: u64,     // 循环长度（不依赖 f32 秒）
}
```

- 采样接口是 `sample(ctx, AnimTime)` → 内部把 `(tick, num/den)` 转成「段内 f32 alpha」后才进 SIMD；**alpha 不参与累加**。
- 相位（sync group 用）= `(tick * 2^k + 归一化余数) / duration_ticks`，用 `u64` 有理数比较，禁止把 `0.1+0.2` 类误差带进同步判定。
- 时长非整 tick 的 clip 在导入期**重采样**到其 `ticks_per_second`（误差 < 0.5 tick），不留浮点时长。

### 4.2 与 `prism_time` 的关系（M）

- 动画吃 `Virtual` 时钟（对齐 `prism_time` 的 L4「动画吃 Virtual」），不直接吃 `Real`。
- 时间推进公式为**有理缩放**：`Δtick = floor(virtual_dt * num/den)`，余数留在 `AnimTime.num/den`，慢动作/时间膨胀/变速不改写时间基。
- 确定性档（`prism_time` 的 `determinism`）：`virtual_dt` 本身是定点/有理，动画侧全程整数，故重放逐 tick 一致。
- 网络档：动画时间由 `server tick` 派生，客户端只做表现插值（§15）。

### 4.3 与 `prism_editor_timeline` 的合流（M）

编辑器时间轴用 `u64` tick + 60/s 默认 + 稳定 `u128` 身份。本规格的桥接规则：

| 方向 | 规则 |
|---|---|
| 编辑器→运行时 | 关键帧的 `(tick, f64 值)` 在导入期转为 `Clip` 的 `(tick, 量化值)`；`ticks_per_second` 取编辑器音频/视频栅格的公倍数（默认 480），保证音乐对齐不漂移 |
| 运行时→编辑器 | 播放位置以 `AnimTime` 上报，编辑器做整数投影（沿用其既有「先整数相减再投影像素」规则） |
| 曲线语义 | Step/Linear/CubicHermite 三者在两侧必须逐位一致：**同一 `HermiteCurve` 实现**（复用 `prism_ui_anim::spline`），禁止两套切线算法 |
| 不做的 | 动画系统不读取编辑器文档、不持有 `Timeline`；两者只通过资产与只读快照交互 |

### 4.4 时间相关的明确禁止项

- 禁止在 `Evaluate` 中读系统墙钟（L2）。
- 禁止用 `f32` 秒累加播放位置（长会话漂移；`prism_time` 已证明必须整数 tick）。
- 禁止用「相位浮点相等」判断循环结束；用整数 tick 与有理比较。

---

## 5. 数据模型 L0

### 5.1 Skeleton（共享只读，M）

```rust
pub struct Skeleton {
    pub joints: JointTable,          // SoA：translation/rotation/scale 分数组
    pub parents: Vec<i16>,           // 拓扑序：parent < child；根为 -1
    pub names: Vec<SmolStr>,         // 重定向与调试用
    pub bind_local: SoaTransforms,   // 绑定姿势（局部）
    pub inverse_bind: SoaMat4,       // 蒙皮用（模型空间逆）
    pub mirror: Option<MirrorMap>,   // 左右映射（成对且自反校验）
    pub retarget: Option<RetargetMap>,
    pub sockets: Vec<Socket>,        // 挂点（名字 + 关节 + 局部偏移）
    pub lod_joint_sets: Vec<JointLod>, // LOD 保留关节集（逐级单调子集）
    pub hash: u64,                   // 兼容性快速比对
}
```

- 关节上限：`joint_count ≤ 1024`（M）；LOD 级别 ≤ 4。
- 拓扑序在导入期校验：`parents[i] < i` 且无环（M，失败即拒绝资产）。
- SoA 布局：每关节 10 个 f32（T3/R4/S3）连续，4 关节 = 40 f32 对齐到 SIMD 批。

### 5.2 Clip（编辑期）与 CompressedClip（运行期，M）

```rust
pub struct Clip {
    pub timebase: ClipTimebase,
    pub tracks: Vec<Track>,          // 每 track 绑定关节 + 通道（T/R/S/自定义）
    pub events: Vec<Event>,          // (tick, id, payload ≤ 64B)
    pub sync_markers: Vec<SyncMarker>,   // (name, phase_num, phase_den)
    pub contact_markers: Vec<ContactMarker>, // (joint, tick 区间, 类型: Plant/Lift/Slide)
    pub root_track: Option<RootTrack>,   // 根位移/朝向（与 §9.5 契约绑定）
    pub additive_ref: Option<RefPoseId>, // 加法动画的参考姿势
}

pub struct CompressedClip {
    pub pages: Vec<Page>,            // 4 KiB 页，可流式加载/随机访问
    pub segments: SegmentTable,      // 每 track × 段：页偏移、位宽、量化边界
    pub constants: ConstantTracks,   // 折叠为常量的轨道
    pub joint_bindings: Vec<u16>,    // 轨道 → 骨架关节
    pub error_report: ErrorReport,   // 实测最大/均方误差（deg / cm）
    pub markers: Markers,            // sync/contact/event 一并压缩存储
}
```

- 编辑期/运行期分离：运行期**不**持有 `Clip` 的稀疏曲线结构，只持有页与段表（M）。
- `error_report` 是资产的一部分，随资产序列化；运行时据此做「精度档」选择（§13.5）。

### 5.3 PoseBuffer / PoseArena / PoseHistory（M）

```rust
pub struct PoseArena {             // 每帧一块，按角色 bump 分配，跨帧复用
    slots: Vec<f32>,               // SoA：slot * joints * 10
    slot_count: u16,               // ≤ 64（M）
    high_water: u16,               // 用于分配计数断言
}

pub struct PoseHistory {           // 环形，固定 4 帧（M：≥2）
    frames: [HistoryFrame; 4],     // { tick, phase, pose: SoaTransforms, root_delta }
    head: u8,
}
```

`PoseHistory` 是三个功能的**唯一**数据来源，不得各自缓存：

1. 惯性化的速度项（§7.2）；
2. URO 降频的中间帧插值（§12.4）；
3. Motion Matching 的轨迹特征与调试回放（§15.4）。

### 5.4 掩码、参考姿势、参数黑板（M）

```rust
pub struct BoneMask { bits: SmallVec<[u64; 16]>, weights: Option<Vec<f32>> } // ≤1024 关节
pub struct RefPose(SoaTransforms);          // 加法动画基准
pub struct AnimParams {                     // 黑板：稳定 id、定长值槽
    ids: ParamTable,                        // ≤ 256 项（M）
    values: [ParamValue; 256],              // f32 / bool / i32 / trigger(bit)
    dirty: u64x4,                           // 位图，驱动增量重编译
}
```

参数 id 由资产编译期分配并持久化（`u16`），运行期禁字符串查找（M）。

### 5.5 句柄与所有权（M）

- 一切跨帧引用为 `Handle<T>`（`u32` 索引 + `u32` 世代）；资产生命周期由 `prism_asset` 的 `Arc` 保证。
- 动画系统不拥有 `Skeleton`/`Clip` 本体，只持有 `Arc<Skeleton>` 与 `Arc<CompressedClip>`（热重载时原子替换指针，§22.2）。
- 每角色的运行时状态是**单一块**（`AnimatorState`），可 memcpy 快照，供网络回滚（§15.3）。

### 5.6 上限表（M，全部在导入期强制）

| 对象 | 上限 | 超限行为 |
|---|---|---|
| 关节数 | 1024 | 拒绝资产 |
| 单 clip 轨道数 | 2048 | 拒绝 |
| 单 track 关键帧 | 262,144 | 拒绝 |
| 事件 payload | 64 B | 拒绝 |
| sync marker / clip | 32 | 拒绝 |
| contact marker / clip | 4096 | 拒绝 |
| 图节点数 | 4096 | 拒绝 |
| 图深度 | 64 | 拒绝 |
| 单图指令数 | 65,536 | 拒绝（编译期） |
| 参数数 | 256 | 拒绝 |
| 每角色查询数 | 64 | 截断 + 诊断（运行期） |
| PoseSlot/角色 | 64 | 编译期拒绝 |
| blendshape 通道 | 1024 | 拒绝 |
| 内存/clip（默认档） | 64 MiB | 拒绝 |

---

## 6. 求值内核 L1

### 6.1 两段式：模板 + 补丁（M，本版关键性能决定）

v0.1 让 Update 相**每帧产出 `EvalPlan`**，等于每帧每角色做一次图编译——这是不可接受的热路径成本。本版改为：

```rust
pub struct PlanTemplate {          // 由图结构决定，仅在拓扑/参数布局变化时重编译
    instrs: Box<[Instr]>,          // 线性指令流（SSA 形式）
    slots: Box<[SlotSpec]>,        // 槽位生命周期（编译期算好，运行期零分配）
    patch_layout: PatchLayout,     // 每帧需写入的字段偏移（权重/时间/查询槽/惯性化句柄）
}

pub struct PlanPatch {             // 每帧原地重填，容量固定
    buf: Box<[u8]>,
}
```

- 只有**结构变化**（状态机换子图、混合空间换三角形、LOD 换关节集）才重编译模板；纯权重/时间变化只写 `PlanPatch`。
- 重编译预算：≤ 8 次/帧/角色（M），超预算排队到下一帧并使用上一模板 + 权重归零过渡（避免卡顿尖峰）。

### 6.2 指令集（M，共 12 条）

```rust
enum Instr {
    Sample { input: u16, out: Slot },
    SampleAdditive { input: u16, ref_pose: u16, out: Slot },   // clip − ref（§6.5）
    BlendLinear { a: Slot, b: Slot, w: PatchRef, out: Slot },  // 局部空间
    BlendMasked { a: Slot, b: Slot, mask: u16, w: PatchRef, out: Slot },
    BlendMeshSpace { a: Slot, b: Slot, w: PatchRef, out: Slot }, // 模型空间混合（§6.6）
    AdditiveApply { base: Slot, add: Slot, w: PatchRef, out: Slot, space: Space },
    Mirror { input: Slot, out: Slot },
    Inertialize { target: Slot, snapshot: u16, t: PatchRef, out: Slot },
    Post(PostOp),                                               // 纯数学，带 alpha
    Copy { src: Slot, dst: Slot },
    Zero { out: Slot },
    Retarget { input: Slot, map: u16, out: Slot },
}
```

- 指令流为 SSA：每个 `Slot` 只被写一次；槽位分配用「逆序活跃区间 + 线性扫描着色」，槽位数 = 最大活跃数（≤64）。
- `Post` 内含子指令（IK 迭代等），但**不含查询**（L4）：查询结果以 `QuerySlot` 形式在 `Patch` 里就位。
- 指令流编译期校验：post 必须在 base 之后（拓扑）、mask 与 post 接管关节集不得冲突、`Inertialize` 引用的 snapshot 必须存在、`PatchRef` 偏移在布局内。

### 6.3 SIMD 与数据布局（M）

- 4-wide 批处理关节；`Sample`/`BlendLinear` 按 `joints % 4` 拆主循环 + 尾部标量。
- 四元数混合走「半球对齐 + 最短弧 slerp」，权重归一化在批内完成；禁止线性插值四元数（除 LOD 远距插值，且需归一化）。
- `Local→Model` 单独一遍（P4），4-wide 矩阵乘，输出三行（TRS 组合）而非 4x4。
- 禁止 gather：所有输入 SoA 已按关节连续。

### 6.4 并行与预算（M）

- 角色级 job；单角色内 `Sample` 可按轨道分块（≥4 块才拆），`Blend` 按关节分块。
- 每帧动画总预算（T0/A0）：`P1 0.35 ms + P2 0.30 ms + P3 1.20 ms + P4 0.25 ms = 2.10 ms`（D）。
- 预算分配器：按「屏幕占比 × 距离 × 可见性」给每角色配额；超配额时按降级阶梯（§18.4）削减，而非拖慢整帧。

### 6.5 加法动画的正确语义（M）

`AdditiveApply` 不是数值减法：

- 平移：`T = T_base + (T_add − T_ref)`。
- 旋转：`q = q_base * (q_ref⁻¹ * q_add)`（增量在**局部**空间，乘法序固定，文档化为右乘）。
- 缩放：`S = S_base * (S_add / S_ref)`（逐分量）。
- 参考姿势来自 `RefPose` 资产（绑定姿势或指定 clip 首帧），必须随 clip 一起版本化。

### 6.6 为什么必须有 Mesh-Space 混合（M）

局部空间线性混合在「瞄准偏移/上半身叠加」上会在极端角度明显失真（肩部塌陷、方向偏）。本版提供 `BlendMeshSpace`：把两路 pose 先转模型空间（每个取该关节的模型变换），混合后再反解回局部（用目标父链的模型变换）。

- 成本：一次额外 `Local→Model`（可只对受影响子链做，M：按子链裁剪）。
- 默认开启于：`AimOffset`、上半身加法叠加、姿态 LOD 插值。
- 约束：mesh-space 混合后必须做「父链一致性修复」，否则子关节漂移（§18 的 INV-007 覆盖此不变量）。

---

## 7. 过渡：惯性化的完整数学

### 7.1 状态与来源（M）

```rust
struct InertializationState {
    // 在"模型空间"记录，避免局部空间逐骨衰减导致的层级误差累积
    offsets: SoaTransforms,     // D = M_old * M_new⁻¹（每关节）
    lin_vel: SoaVec3,           // 模型空间线速度差（来自 PoseHistory 相邻帧）
    ang_vel: SoaVec3,           // 轴角速度差（rad/s）
    duration: f32,              // 0.08..0.40（D）
    elapsed: f32,
    root_carry: Vec3,           // 根位移残差，交给角色控制器（§9.5）
}
```

速度**必须**来自 `PoseHistory`（相邻两帧 pose 差分 ÷ dt），不得靠「再求值一次旧图」——后者会让 §7 的成本优势归零（v0.1 的隐含错误）。

### 7.2 衰减基函数（M）

设归一化时间 `x = elapsed / duration`，`S(x) = 6x⁵ − 15x⁴ + 10x³`（smootherstep：`S(0)=0, S(1)=1, S'(0)=S'(1)=S''(0)=S''(1)=0`）。

残差（平移，逐分量）：

```
r(x) = o0 · (1 − S(x)) + v0 · T · x · (1 − x)³
```

边界条件：`r(0)=o0`、`r'(0)=v0·T`（速度连续，C1）、`r(1)=0`、`r'(1)=0`。
`r''(0) = −6·v0·T`，故**加速度在起点有界跳变**（上界 `6|v0|/T`），并非 C2；这是有意的取舍：视觉只需 C1，追求 C2 会引入额外过冲。文档明确写出，避免后续实现者误以为能做到 C2。

旋转：设 `q_off = q_new⁻¹ · q_old`（半球对齐取最短弧），`axis, angle = axis_angle(q_off)`，角速度 `ω0`：

```
θ(x) = angle · (1 − S(x)) + |ω0| · T · x · (1 − x)³
q_res(x) = exp( axis_of(ω0) · (|ω0|·T·x·(1−x)³) ) ∘ exp( axis · θ(x) )
```

两段旋转的复合序固定为「速度项在前、偏移项在后」，并写入不变量（INV-011）。若 `ω0` 与 `axis` 共线，可合并为单次轴角（快速路径）。

### 7.3 模型空间衰减与再局部化（M）

1. 转移帧：对每个受影响关节取 `M_new`（本次 Evaluate 产出）与 `M_old`（`PoseHistory`），`D = M_old · M_new⁻¹`。
2. 衰减期：`M_final = D(x) · M_new`。
3. 再局部化：`L_final = M_parent_final⁻¹ · M_final`（按拓扑序一遍）。

代价：每帧一次额外 `Local→Model`，仅转移窗口内存在；实测预算 ≤ 0.08 ms/角色（D）。

### 7.4 打断、叠加与时长自适应（M）

- **打断**：新转移到来时，旧残差不清零，而是**并入新快照**：`D_new ← D_new · D_old(x_now)`，再以新 `T` 重启。避免「打断即跳变」。
- **时长自适应**：`T = clamp(k_v · |v0| / a_max + k_o · |o0| / o_max, 0.08, 0.40)`，`a_max/o_max` 按关节类别给常量；远距/低优先级角色取上限（省算力）。
- **根运动**：根关节不参与衰减。根残差 `root_carry` 交给角色控制器，在同一窗口内以相同 `S(x)` 衰减位移/朝向，保证「人落地位置不变、姿势不突变」（§9.5）。
- **兜底**：`CrossFade` 仅在「需要两路同时呈现」（如过场双人合体动作）时显式启用，并计入双倍求值成本。

### 7.5 验收（M）

- 转移窗口内相邻帧姿势角速度变化 ≤ 阈值（`≤ 0.5 rad/s²` 的 95 分位，D）。
- 千组随机转移对的黄金姿势对比：无穿插（胶囊体重叠检测）、无 NaN。
- 打断测试：连续 3 次转移后残差单调收敛，无振荡。

---

## 8. 图与节点 L2

### 8.1 类型化引脚与编译期校验（M）

```rust
trait AnimNode: Reflect {
    const TYPE_ID: u16;                       // 资产稳定 id；未知 id → 直通 + 诊断（前向兼容）
    fn pins(&self) -> PinSchema;              // 输入/输出类型 + 基数
    fn update(&mut self, ctx: &mut UpdateCtx);          // P1：仅算权重/时间/转移，禁查询
    fn declare_queries(&self, out: &mut QueryDecl);     // P1：声明查询需求（L4）
    fn binds(&self) -> AccessSet;             // 读/写关节集、mask 集（编译期冲突检测）
    fn compile(&self, b: &mut PlanBuilder) -> Slot;     // P1 末：产出指令（模板）
    fn phase(&self) -> NodePhase;             // Base | Post
}
```

校验清单（编译期，全部 M）：引脚类型匹配、无环（状态机经显式反馈边）、post 在 base 后、mask/接管冲突、指令数上限、槽位数上限、`AccessSet` 冲突、`declare_queries` 数量上限。

### 8.2 状态机（Mecanim/UE 式，M）

- `states` 内嵌子图；`transitions` 带条件、`BlendKind`（默认 `Inertialize`）、`duration`、`EaseCurve`、`interruptible`。
- `any_state` 转移；转移优先级显式排序（同帧多条件命中取首个，且诊断记录被抑制的转移）。
- 参数来源只能是被黑板驱动的普通参数，禁止节点内读 ECS（L3）。
- 转移判定在 P1 早期执行，同帧最多一次转移（M），防止抖振。

### 8.3 混合空间与选择器（M）

- 1D/2D：2D 用 Delaunay 三角剖分 + 重心权重；三角形在导入期预计算并缓存（运行期不平局）。
- **定位**：混合空间是**兼容路径**，新内容优先用 `Chooser`（参数表→clip 权重）或 Motion Matching；`BlendSpace` 保留以兼容既有资产，文档与工具明确标注「legacy」。
- `Chooser`：`(参数区间 → 若干 clip + 权重 + 相位偏移)` 的扁平表，编译为常量表 + 二分查找，运行期 O(log n) 且无分配。
- 与 `SyncGroup` 联动：样本按归一化相位重采样（§8.4），且**游标失效**（§4、§13.4）。

### 8.4 SyncGroup / SyncMarker（M）

- 组内由「当前权重最高者」驱动相位；混合时按相位重采样。
- 相位用有理数（`phase_num/phase_den`），比较用交叉乘，不用 f32。
- 重采样的游标处理：相位跳变超过 1 个 tick 即失效游标，回退到「段表二分 + 段内插值」；命中率计入诊断（`cursor_hit_rate`），目标 ≥ 95%（D，仅单调播放场景）。

### 8.5 分层 / 加法 / 镜像（M）

- `Layer` + `BoneMask`：override / additive 两种；mask 支持 bit + 可选权重。
- `Additive`：语义见 §6.5；池化默认「mesh-space」（§6.6）。
- `Mirror`：依赖骨架 `MirrorMap`（导入期校验自反、成对）；镜像时符号处理（旋转 y/z 分量取反）与根位移镜像，以及 mirror 后的 `SyncMarker` 相位映射（左右脚互换）一并定义。
- 分层与 post 的接管集冲突在编译期告警（M：warning + 运行时诊断计数，不静默）。

---

### 8.6 蒙太奇、槽位与通知（M）

游戏逻辑（战斗/交互/表演）需要「在基础移动之上插入一段按规则可打断的动作」，并要在**精确帧**触发判定。v0.1 只有事件，缺这一层；`prism_gameplay_design_zh.md:909,933` 明确期待「能力→蒙太奇、AnimNotify→命中帧」。

- **Slot（槽位）**：图中的特殊节点，声明「覆盖哪些骨骼」（掩码驱动）；base 层在掩码外照常输出。槽位 ≤8 个/角色，掩码预编译为 u64 位图（≤1024 关节），权重固定优先级。
- **Montage（蒙太奇）**：由 ≥1 个 section 组成的独立片段，支持 `play(montage, section, rate, start_tick)`、`jump(section)`、`stop(blend_out)`；进入/退出默认走惯性化（§7）；同槽位新蒙太奇打断旧蒙太奇时，旧残差并入新快照（§7.4）。
- **变速**：`rate` 为有理数（与 §4 一致），禁止 f32 秒累加。
- **Section 跳转**：只允许在 notify 边界或显式调用；跳转后相位按 section 起点重算（有理数），误差为 0。
- **Notify（通知）**：`Notify{tick_offset, kind, payload}`，在 P1 按 tick 精确触发，同 tick 内按声明序，保证：
  1. **不丢帧**：一帧跨过多个 notify 时全部按序触发，不得只触发最后一个；
  2. **不重复**：以「上次已触发 tick」为界；回滚后按重放重新触发（D0）；
  3. **语义分级**：`NotifyKind::Gameplay`（命中判定/生成投射物/施加效果）由权威侧触发并随快照重放；`NotifyKind::Cosmetic`（音效/VFX/Cue）可本地触发、可丢；
  4. **有界**：每角色每帧 notify ≤64，超出拒绝并诊断（同 SAF-06 防护）。
- **与事件的关系**：`AnimEvent` 是资产内的表现事件；`Notify` 是**带游戏语义、参与确定性与网络重放**的那一类。二者共用触发机制，语义分级不同（本版对 v0.1「只有事件」的修正）。
- **命中帧对齐**：判定窗口用 §9.3 的 `ContactMarker` 表达（作者权威）；notify 只做触发，不在运行时用射线反推「打到没打到」。
- **验收（M）**：D0 重放下 notify 的次数与顺序完全一致；跳 section 后相位误差为 0；打断无可见跳变（FX-03）。

## 9. 程序化修正与查询契约

### 9.1 post 节点清单（M）

| 节点 | 作用 | 查询需求 | 默认 alpha |
|---|---|---|---|
| TwoBoneIK | 手/脚两骨解析 IK | 无 | 1.0 |
| FABRIK | 多骨链迭代 IK | 无 | 1.0 |
| LookAt | 头/眼看向，带角度/速度约束 | 无（目标来自 P0） | 0.7 |
| FootContact | 脚贴地：高度修正 + 盆骨下压 | 每脚 1 条竖直射线（P2） | 1.0 |
| MotionWarp | 按目标弯曲根运动 | 无（目标来自 P0） | 1.0 |
| AimOffset | 上身/武器瞄准偏移 | 无 | 1.0 |
| ContactIK | 手/身体接触点对齐（扶墙/抓握） | 点采样/扫掠（P2） | 1.0 |
| SecondaryBridge | 把二次运动需求交给布料/发丝（§10） | 无 | 1.0 |

### 9.2 post 段的执行序（M）

`TwoBoneIK/FABRIK → AimOffset → LookAt → FootContact → ContactIK → MotionWarp`，理由：先解链内约束，再做全局贴合，最后弯曲根运动。顺序由 `AccessSet` 与显式 `order` 字段共同决定，编译器校验无环、无同关节写冲突。

### 9.3 查询契约（M，解决 v0.1 的结构性矛盾）

- **接触时序是作者权威**：`ContactMarker`（Plant/Lift/Slide）决定「脚是否该贴地」，来自动画数据，不来自物理查询。
- **查询只做几何修正**：`FootContact` 在 P2 发一条竖直射线，取地面高度与法线；射线原点来自 `PoseHistory` 的上一帧脚位置（一帧延迟），并用当前帧脚速做线性外推补偿（≤ 1 cm 误差，D）。
- **预算**：每角色每帧 ≤ 4 条射线（主角 ≤ 8）；超出按优先级截断并计数。
- **失败语义**：查询未命中/无效槽 → 该 post 节点 `alpha=0`（退化为原姿势），不报错、不阻塞。
- **可选严格模式**（仅主角/过场）：P2 后对需要精确落点的角色做**二次评估**（P3′），成本计入预算，且必须在 `PlanTemplate` 中显式标记 `two_pass`，不允许隐式触发。

### 9.4 与编辑器/关卡数据的边界（M）

- `QueryProvider` 是 trait（§21.3）：默认接 `prism_physics_core` 的 BVH/射线；编辑器预览可注入「静态高度场」，保证编辑器与运行时观感一致。
- 地面高度场（`GroundField`）可选预烘焙，用于 T2/T3 降级路径（无物理查询也能量化贴地）。

### 9.5 Root Motion 契约（M）

- `RootTrack` 在 P4 产出 `RootMotionOutput { delta_translation, delta_yaw, tick_span }`，由 `prism_character_controller` 消费。
- 动画不直接写世界变换；控制器决定「接受/缩放/拒绝」（例如被墙阻挡时按碰撞削减位移）。
- 惯性化窗口内的 `root_carry` 与控制器位移同窗衰减；两系统通过 `tick` 对齐，禁止各自用 dt 累加。
- 被拒绝的位移不得丢弃：记入 `rejected_motion` 供调试与后续补偿（避免「踩空/穿模」）。

---

## 10. 形变、二次运动与物理耦合

### 10.1 为什么单列一章

仓库里已有 15,743 行 AAA XPBD 布料（`prism_render_architecture::cloth`，含 `anim-drive` 约束、GPU kernel、LOD、绘制约束）与发丝-碰撞体投影（`prism_hair_gpu`）。动画系统若只写一句 `SpringBone`，这些资产就永远无法被正确驱动。本章定义**驱动契约**，不是重新实现布料。

### 10.2 帧内顺序与所有权（M）

| 阶段 | 谁写 | 谁读 | 规则 |
|---|---|---|---|
| P4 | 动画 | — | 产出 `BonePalette` + `AnimDrive`（骨骼目标/权重/掩码） |
| P5 | GPU 形变 | 动画 palette | morph/deformer 只影响渲染顶点，不影响骨骼 |
| P6 | 布料/发丝 | `AnimDrive` + 碰撞体代理 | 求解后**不回写**骨骼；被接管的骨骼在 P4 输出标 `driven_by_sim` |
| P7 | 渲染 | P5/P6 结果 | 无回读 |

- 被布料接管的关节（裙子覆盖的腿、披风覆盖的背）在动画输出中仍计算，但渲染时由布料顶点覆盖；**不允许**布料改写骨骼导致 gameplay 位置漂移。
- 发丝：以头/肩关节为根，碰撞体来自角色胶囊 + 骨骼代理；`prism_hair_gpu` 已有 body-collider 投影，动画只提供「根变换 + 速度」，不重复实现投影。

### 10.3 确定性（M）

- 布料/发丝在 T1/T0 默认跑固定 tick（与 `prism_time` 的 `Fixed` 同频），保证重放一致；T2/T3 可降频，但**不得**影响权威状态（L1）。
- 求解器输入只来自 P4 的快照（不可变），因此「同快照 → 同结果」可测（REL-06）。
- NaN/发散护栏：任一分量非有限或速度超阈值 → 该帧冻结并回退到上次有效状态 + 诊断计数（禁止整帧崩溃）。

### 10.4 与 URO / LOD 的交互（M）

- 降频角色：布料以「低阶积分 + 冻结窗口」运行；冻结起点必须对齐 `tick` 整数边界，避免撕裂。
- LOD 切换：布料/发丝切换子集时，用 `PoseHistory` 的姿势插值做 2–4 帧过渡，禁止瞬切（§12.4）。
- 不可见角色：布料直接停止并保留最后状态；重新可见时按 1 帧「预热 + 惯性化」恢复，避免弹跳。

### 10.5 预算（D）

| 项 | T0 | T2 |
|---|---|---|
| 主角布料（8k 粒子） | 0.9 ms GPU | 0.5 ms |
| 8 个近景 NPC 布料 | 1.2 ms GPU | 0.6 ms |
| 发丝（4 缕 × 2k 段） | 0.8 ms GPU | 0.4 ms |
| 动画侧驱动开销（P4 内） | ≤ 0.05 ms | ≤ 0.04 ms |

---

## 11. 面部

### 11.1 数据模型（M）

```rust
pub struct BlendShapeSet {
    pub channels: Vec<Channel>,        // ≤ 1024；名字 + 语义（ARKit 兼容命名优先）
    pub deltas: SparseDeltas,          // 每顶点 ≤ 8 影响；量化 8/16 bit 两档
    pub correctives: Vec<Corrective>,  // 组合驱动（如 嘴张 + 嘴角 的修正）
    pub lods: Vec<ChannelLod>,         // 逐级保留通道子集
}

pub struct FacialRig {
    pub logic: ExprGraph,              // 小表达式图（≤ 256 节点），CPU 求值
    pub jaw_bones: SmallVec<[u16; 8]>, // 下颌/舌/眼球等骨骼通道
    pub eye: EyeRig,                   // 注视/会聚/眨眼
}
```

- 通道值域 `[0,1]`（或 `[-1,1]` 对称通道），一律 f32，但**存储**量化（§13.2）。
- 表情驱动优先级：`RigLogic 输出 > 作者曲线 > 程序化微表情（呼吸/眨眼）`；冲突时后者被衰减而非覆盖。

### 11.2 求值路径（M）

- `FacialRig::logic` 在 P3 求值（纯函数），输出通道权重；顶点混合在 P5（GPU compute：逐顶点最多 8 通道加权）。
- 面部**不进** `PoseArena` 的骨骼槽位（通道与关节是两套数据），但共享同一帧相位与预算。
- 预算：T0 主角面部 ≤ 0.25 ms CPU + 0.2 ms GPU（D）。

### 11.3 口型与语音（M）

- 口型来自**离线音素轨**（资产：`(tick, phoneme, weight)`），运行期只做插值，不跑识别模型（避免非确定性与预算抖动）。
- 编辑器可用语音识别生成音素轨，但产物是资产，运行时不依赖。
- 与 `prism_audio_*` 的同步以 `tick` 对齐，允许 ±1 tick；不允许按音频回调驱动动画时间基（L2）。

### 11.4 失败与降级（M）

- 通道缺失 → 该通道权重为 0 并诊断；不 panic。
- 修正形变导致的过冲 → 逐顶点钳制到绑定形状的包围盒扩张范围内（防「脸炸开」）。
- 面部专项质量指标：表情切换无「塑料感」抖动（通道速度限幅）、眨眼与注视的自然度由黄金姿势帧覆盖（§19.3）。

---

## 12. GPU、群体与 LOD

### 12.1 原则：GPU 只做表现（M）

Prism 是 GPU-driven 引擎（`prism_render_gpudriven`、`prism_virtual_geometry_gpu`）。动画必须给出 GPU 路径，但**GPU 结果永不参与权威状态**（L1）：不做回读、不驱动 gameplay 判定、不做网络同步。这条原则同时解决了「GPU 路径破坏确定性」的顾虑。

### 12.2 三条表现路径（M）

| 路径 | 适用 | 数据 | 成本模型 |
|---|---|---|---|
| **CPU 蒙皮** | 主角/近景（≤8 角色） | `BonePalette` 上传，顶点着色器蒙皮 | CPU 已算完，GPU 顶点阶段 |
| **GPU 采样 + 蒙皮** | 中景（≤64 角色） | `CompressedClip` 页常驻显存；compute 采样 + 混合 + 蒙皮写骨骼/顶点缓冲 | 每角色一次 dispatch，可按角色合批 |
| **VAT / 群体** | 远景/人群（≤1000） | 预烘焙顶点动画纹理（8–16 fps + 着色器插值 + 每实例相位偏移） | 单 draw + 纹理带宽 |

- 路径选择由 LOD 系统在 P1 决定，写入 `SkinningBackend` 枚举；切换必须做 2–4 帧姿势插值（§12.4）。
- VAT 不参与 gameplay：远景点位命中判定走简化胶囊，不走 VAT 顶点。

### 12.3 显存与带宽（D）

| 项 | 预算 |
|---|---|
| 单角色压缩动画常驻（默认档） | ≤ 1.5 MiB / 角色分钟 |
| 骨骼 palette（200 关节，DQS） | ≤ 12.8 KiB / 角色 |
| VAT（1000 角色共享骨架） | ≤ 32 MiB / 动作集 |
| 每帧动画相关上传 | ≤ 2 MiB（T0） |

### 12.4 LOD / URO 与「不跳变」（M）

- LOD 级别：屏幕占比 + 距离 + 可见性，滞回阈值防止抖振（进入/退出阈值差 ≥ 15%）。
- URO（降频）：按 LOD 把求值频率降到 1/2、1/4；中间帧用 `PoseHistory` 插值（位置 lerp、旋转 slerp、根位移线性）。
- **切换不跳变**：LOD 切换时强制 2–4 帧姿势插值窗口；窗口内禁用惯性化（避免两层插值叠加）。
- 关节子集切换：`JointLod` 必须是单调子集（低级 ⊆ 高级的保留集）；缺失关节用最近的保留祖先变换驱动（导入期预计算权重映射），避免「手臂消失」。

### 12.5 群体调度（M）

- 预算分配：全局动画预算按「可见像素 × LOD 权重」分给各角色，超出部分降级（§18.4），不排队等待。
- 合批：同一骨架 + 同一 clip 集合的群体共享 plan 模板与压缩页，指令流只做参数替换（M：避免 1000 份模板）。
- 相位错开：群体实例的初始相位由 `(entity_id * 黄金比例) mod 1` 生成，消除「整齐划一」的假感（FX-09）。

---

## 13. 压缩

### 13.1 目标与档位（M）

| 档 | 用途 | 旋转误差 | 平移误差 | 相对未压缩 |
|---|---|---|---|---|
| Q0 无损/近无损 | 主角特写、过场 | ≤ 0.05° | ≤ 0.02 cm | 3–5× |
| Q1 默认 | 常规角色 | ≤ 0.3° | ≤ 0.1 cm | 8–15× |
| Q2 远景 | NPC/群体 | ≤ 1.0° | ≤ 0.5 cm | 20–40× |

误差是**实测**（`error_report`），不是设计标称；未达档位则拒绝构建（M）。

### 13.2 算法（M）

1. **关键帧削减**：逐通道 Douglas–Peucker（误差界 = 档位阈值），保留同步标记/接触标记附近的帧（不可削）。
2. **量化**：旋转用「最小三分量 + 重建第四分量」（避免 4 分量冗余），平移按骨骼长度归一化后量化，缩放单独通道。
3. **误差驱动的分段位宽搜索**（这是「降一个量级」的真正来源，v0.1 缺失）：
   - 候选段长 `L ∈ {8, 16, 32, 64}` 帧；候选位宽 `b ∈ {8, 10, 11, 12, 14, 16}`；
   - 对每 (段, 通道组) 组合计算实测最大误差，选**满足档位的最小总比特**；
   - 段边界落在同步标记上时优先（保证相位重采样精度）。
4. **常量轨折叠**：全段方差 < 阈值 → 存单值（不占段表）。
5. **页化**：每页 4 KiB，段不跨页（页内填充），支持随机访问与流式加载；页头含 CRC + 长度（安全边界，§16.2）。
6. **可选熵编码**：量化残差可接 range coder（默认关，开启后解码成本 +15%，仅在存储受限档启用）。

### 13.3 解码契约（M）

- 解码器是**有界流读取器**：每次读位前校验剩余比特；页 CRC 不符即整页标记失败。
- 解码输出到预分配 SoA；单次采样分配 0 次（分配计数断言）。
- 解码器对任意输入不 panic、不越界、不做无界循环（§16.1，SAF-12）。
- GPU 与 CPU 解码必须**同源**：同一份位流、同一套量化边界；GPU 侧只换实现不换语义（parity 测试，§25 的 G6）。

### 13.4 与游标/相位的关系（M）

- 游标 `SamplingContext` 只在「同 track 单调推进且步长 ≤ 段长」时有效；以下事件强制失效并回退二分：相位重采样、反向播放、变速跨越段边界、LOD 换关节集、Mirror。
- 失效代价上限：2 次二分（≤ 12 次比较），实测 ≤ 0.02 ms/角色（D）。
- `cursor_hit_rate` 作为诊断指标暴露，低于 80% 视为配置问题（S）。

### 13.5 精度档运行时切换（S）

`error_report` 允许运行时按 LOD 选不同压缩档（同一 clip 存多档）；切换必须发生在 tick 边界且伴随一次姿势插值，禁止中途换档。

---

## 14. 重定向

- **映射**：关节名 + 层级 + 绑定姿势差；`RetargetMap.src_to_dst` 为 `i16`，`-1` = 丢弃。
- **变换**：在采样后的 local pose 上做「源→目标」的旋转增量迁移 + 平移按骨骼长度比例缩放 + 可选 IK 对齐（脚/手落点）；不改变压缩位流。
- **通用骨架（humanoid）**：预置映射（类 Unity Avatar / UE IK Retargeter 的链定义），支持逐关节覆盖。
- **体型差异**：`scale_ratio` 逐链配置；极端比例（> 2×）必须走 IK 对齐，否则接受「拉伸」并在工具中警告。
- **性能**：重定向作为指令流中的 `Retarget` 指令（§6.2），成本 ≤ 0.05 ms/角色（D）；不在采样内做（避免污染压缩快路径）。
- **验收**：源/目标骨架的黄金姿势对（≥ 20 组），关节角度误差 ≤ 2°、脚部漂移 ≤ 1 cm（D）。

---

## 15. 网络、确定性与回放

### 15.1 诚实的确定性分级（M，取代 v0.1 的过度承诺）

| 级别 | 保证 | 条件 |
|---|---|---|
| **D0** | 同二进制 + 同平台 + 同档位 → 逐帧 bit 一致 | 默认（f32 + 固定 SIMD 代码路径 + 固定遍历序） |
| **D1** | 跨平台（x86-64/ARM64）→ 逐帧一致 | 需 `fixed_point` feature：全链路定点（采样/混合/IK 上限迭代/根位移），性能约 −15%（D） |
| **D2** | 跨版本 → 一致 | 不承诺；版本升级需回放兼容测试，失败即标记「不兼容」 |

v0.1 的「同输入多端 bit 级一致」被删除：在 f32 + 可变宽 SIMD + 浮点比较驱动的 IK 迭代下不可兑现。D1 是可选交付，不是默认承诺。

### 15.2 权威与表现分离（M）

- 权威：P1–P4（含 root motion 结果）、状态机当前态、相位、参数黑板。
- 表现：P5–P7（蒙皮/形变/布料/发丝）不参与同步，不回滚。

### 15.3 快照与回滚（M）

- `AnimatorState` 单块可 memcpy（§5.5），含：时间基、状态机栈、参数值、惯性化状态、PoseHistory 头（**不含** pose 本体，回滚后由重放重建）。
- 回滚重放：恢复 `tick` + 参数 + 状态机 → 重算 P1–P4；要求 D0 级一致。
- 带宽：每角色每 tick ≤ 48 B（参数增量 + 状态机 id + 相位）；群体用「共享 clip + 个体相位偏移 + 参数压缩」降低到 ≤ 8 B/tick（D）。

### 15.4 客户端预测与服务端纠正（M）

- 客户端预测：动画跟随本地预测的移动状态（速度/朝向），不等服务器。
- 服务端纠正：只纠正**权威的 root motion 结果与状态机状态**（id 级），不纠正姿势；客户端收到纠正后走一次惯性化过渡（复用 §7），避免瞬移。
- 反作弊：服务端校验位移速率上界与状态机合法性（非法状态机转移 = 拒绝 + 计数），并限流（接 `prism_anticheat_design_zh.md`）。

### 15.5 Motion Matching（可选，S）

- 独立 crate `prism_anim_motion_matching`，非默认构建。
- 检索：经典 KNN（k-d 树 / 分层聚类），特征 = 关键关节位置/速度 + 未来轨迹；**无神经网络**。
- 特征提取与检索器分离为 `Matcher` trait（§21.4），学习式实现可后接，不改架构。
- 预算：查询 ≤ 0.15 ms/角色（D，k=8，特征维 ≤ 48）；数据库 ≤ 256 MiB（超限必须分片）。
- 与惯性化联动：切入匹配帧时强制走 `Inertialize`，时长按速度自适应（§7.4）。

---

## 16. 安全（SAF）

**威胁模型（M）**：动画资产来自不可信来源（Mod、市场、DLC、外包交付）；编辑器插件图由第三方编写；网络对端可发送非法状态；热重载文件落盘可被替换。设计假设「所有输入都是敌意的」，安全目标不是「不崩」，而是**不崩、不越界、不无限占用、不因失败而不一致**。

### 16.1 需求表

| ID | 需求 | 验收 |
|---|---|---|
| SAF-01 | 所有解码器为有界流读取器：读位/读字节前校验剩余长度；页 CRC 不符即整页失败 | fuzz + 恶意资产集 |
| SAF-02 | 禁止递归遍历图/骨架/表达式；一律显式栈 + 深度上限（图 64、表达式 32、骨架 1024） | 代码审查 + 构造深链测试 |
| SAF-03 | 解码/编译路径使用可检查算术（`checked_*` 或 `overflow-checks` 开启）；任何 `a * b` 在分配前先验上界 | 单测注入 `usize::MAX` 边界 |
| SAF-04 | 运行时核心 `#![forbid(unsafe_code)]`；GPU/驱动边界 crate 允许 `unsafe` 但必须有 SAFETY 注释与审查清单 | CI `cargo geiger` + 审查 |
| SAF-05 | NaN/Inf 闸门：解码后、参数写入时、pose 输出（debug）三处校验；非法值 → 该通道回退参考值 + 计数 | 属性测试注入非有限值 |
| SAF-06 | 指令炸弹防护：图节点 ≤4096、深度 ≤64、指令 ≤65536、编译预算 ≤2 ms/资产；超限拒绝 | 恶意资产集 |
| SAF-07 | GPU 越界防护：上传前重映射骨骼索引并校验 `< palette_len`；着色器内二次钳制；资产不得提供裸缓冲偏移 | GPU 侧 negative 测试 |
| SAF-08 | 资产安装原子化：候选构建 + 校验通过后一次性换指针；禁止对活跃数据做部分覆盖 | 并发热重载压力测试 |
| SAF-09 | 热重载限额：单文件 ≤64 MiB、频率 ≤1 次/秒/资产、失败回滚上一版本 | 速率与体积测试 |
| SAF-10 | 网络输入校验：状态机 id/参数索引/相位必须落在资产声明范围内；非法即丢弃并计数（不踢人，但限流） | 协议 fuzz + 对端模拟 |
| SAF-11 | 内存预算：单 clip ≤64 MiB、全动画资产预算可配（默认 1 GiB）、超限按 LRU 驱逐并诊断 | 大资产/多资产压力测试 |
| SAF-12 | Fuzz 目标 ≥5 个（解码、图编译、重定向映射、相位重采样、网络状态解码），CI 夜间跑满 10 分钟无 panic/OOM | 持续 fuzz |
| SAF-13 | 供应链：`deny.toml` 准入；运行时不新增 `build.rs`；依赖新增需审查记录 | CI |
| SAF-14 | 参数洪泛：参数写入只允许已声明 id；trigger 同帧多次置位合并为一次 | 单测 |
| SAF-15 | 失败确定性：同一非法资产在所有端必须**同点失败**（在加载期拒绝，而非运行期偶发） | 跨端一致性测试 |
| SAF-16 | 诊断信息不泄露绝对路径/用户名；发布构建去掉源路径 | 发布构建审查 |

### 16.2 攻击面与缓解

| 攻击面 | 典型攻击 | 缓解 |
|---|---|---|
| 压缩位流 | 超长段、页长度撒谎、越界位宽 | 段表上限 + 页 CRC + 逐段位宽范围校验（SAF-01/03） |
| 图资产 | 巨型图、环、递归展开 | 结构上限 + 拓扑校验（SAF-02/06） |
| 骨架 | 父索引成环、越界索引 | 导入期拓扑校验 + 运行期 debug 断言 |
| 重定向映射 | `i16` 越界、成环 | 映射表构建期校验 |
| 网络 | 伪造状态机 id、相位 | 白名单校验 + 限流（SAF-10） |
| 热重载 | 半写文件、超大文件、频繁替换 | 原子安装 + 限额（SAF-08/09） |
| GPU | 索引越界读、除零（骨骼长度） | 重映射 + 钳制 + 除零保护（SAF-07） |
| 编辑器插件 | 恶意节点读内存/死循环 | 核心无脚本；节点是编译期代码，插件走代码审查 |

### 16.3 明确的安全非目标

- 不防「有代码执行权限的本地攻击者」（Mod 若以原生代码形式加载，属插件审查问题）。
- 不承诺 GPU 驱动层鲁棒性（驱动崩溃无法在应用内恢复）；只保证不向驱动提交非法数据。

---

## 17. 性能（PERF）

### 17.1 预算表（A0 场景，毫秒/帧）

| 相位 | T0 | T1 | T2 | T3 |
|---|---|---|---|---|
| P1 Update | 0.35 | 0.30 | 0.45 | 0.30 |
| P2 Query | 0.30 | 0.25 | 0.20 | 0.10 |
| P3 Evaluate | 1.20 | 1.00 | 1.60 | 1.00 |
| P4 Resolve | 0.25 | 0.20 | 0.30 | 0.20 |
| **动画合计（CPU）** | **2.10** | **1.75** | **2.55** | **1.60** |

GPU 预算：蒙皮 0.6 ms、形变 0.4 ms、布料 1.5 ms、发丝 1.0 ms（T0）；T2 对应减半。

内存：压缩资产 ≤1.5 MiB/角色分钟、运行时状态 ≤96 KiB/角色、**每帧分配次数 = 0**（稳态）。

### 17.2 需求表

| ID | 需求 | 验收 |
|---|---|---|
| PERF-01 | 稳态每帧动画系统堆分配为 0（除首次预热与资产加载） | 计数分配器断言（dev/CI） |
| PERF-02 | 热路径禁止锁、`HashMap`、虚分派、格式化、`Arc::clone` | 代码审查 + 禁用 API lint |
| PERF-03 | 数据布局 SoA + 4-wide；禁止 gather；单角色采样按轨道分块 | 基准 + 反汇编抽查 |
| PERF-04 | 模板/补丁两段式：结构不变时每帧不重编译指令流 | 计数断言（重编译次数 ≤8/帧/角色） |
| PERF-05 | 角色级并行，批大小自适应；`P2` 查询与 `P3` 求值在角色内串行、角色间无序 | 扩展性测试（1→48 角色近线性） |
| PERF-06 | 关键计数器：各相位耗时、指令数、槽位数、游标命中率、查询命中率、降级次数、重编译次数、压缩解压吞吐 | `prism_diagnostic` 面板 |
| PERF-07 | CI 性能门禁：criterion 基准，回归 >5% 失败；专用 runner，取 30 次中位数，剔除离群 | CI job |
| PERF-08 | 群体规模测试：1000 实例（VAT）≤ 0.8 ms CPU + ≤1.2 ms GPU（T0） | 场景基准 |
| PERF-09 | 压缩构建吞吐 ≥ 30 秒动画/秒（单核，Q1 档）；解码 ≥ 200 万关节帧/秒/核 | 构建基准 |
| PERF-10 | 上采样：`PoseHistory` 插值成本 ≤0.02 ms/角色；惯性化 ≤0.08 ms/角色 | 微基准 |
| PERF-11 | 帧时间抖动：动画相位 p99 ≤ 1.5× 中位数（避免长尾卡顿） | 采集统计 |
| PERF-12 | 预算超限必须降级而非拖慢：单帧动画总耗时不得超预算 110% | 压力场景（48 NPC 全近景） |

### 17.3 优化优先级（按收益/成本比，M 排序依据）

1. 模板/补丁（消除每帧编译）——收益最大，成本最低。
2. 零权重剪枝 + 常量轨折叠（跳过无贡献采样）。
3. SoA + 4-wide + 游标（摊销采样）。
4. 群体共享模板 + 合批（避免 1000 份指令流）。
5. GPU 采样/蒙皮（把中景角色从 CPU 移走）。
6. VAT（远端彻底不采样）。
7. 降频与降级（保帧率底线）。

### 17.4 反模式（明确禁止）

- 每帧为每角色新建 `Vec<Instr>` / `Vec<Query>`。
- 用 `f32` 秒累加时间后再转 tick。
- 在 `Evaluate` 内做 `sort`/`dedup`/字符串拼接。
- 为「将来可能用到」保留全量 pose 历史（只留 4 帧）。
- 用 `RwLock<Asset>` 保护热路径读（用 `Arc` 快照替换）。

---

## 18. 可靠性（REL）

### 18.1 错误模型（M）

```rust
enum AnimError {
    AssetRejected { reason: AssetReject, page: Option<u32> }, // 加载期，致命但不崩
    DataInconsistent { invariant: InvariantId },              // 运行期，降级
    BudgetExceeded { phase: Phase, over_us: u32 },             // 运行期，降级
    UnsupportedNode { type_id: u16 },                          // 前向兼容，直通
    ExternalQueryFailed { slot: u16 },                         // 退化为 alpha=0
}
```

- 全部 `Result`，禁止 `unwrap`/`expect`/`panic!`（L6 + §2.1 的 clippy 门禁）。
- 错误必须**带上下文**（资产 id、节点 id、tick），否则视为不可诊断（REL-11）。

### 18.2 降级阶梯（M）

| 级 | 触发 | 动作 | 恢复 |
|---|---|---|---|
| L0 全开 | 预算内 | 正常 | — |
| L1 减 post | P3 超预算 20% | 按优先级关闭 LookAt/ContactIK/MotionWarp | 连续 60 帧低于预算 80% |
| L2 降频 | 仍超 | 非主角 URO → 1/2、1/4，`PoseHistory` 插值 | 滞回 120 帧 |
| L3 简化图 | 群体过载 | 只用单 clip + 惯性化，跳过分层/加法 | 退出拥挤画面 |
| L4 参考姿势 | 资产失败/数值发散 | 绑定姿势 + 诊断标记（不冻结整帧） | 资产重载或人工 |

- 降级/恢复均带滞回（防抖振），且每次切换计数入诊断（PERF-06）。
- L4 不得静默：HUD/日志/遥测至少一处可见（发布构建也要计数）。

### 18.3 需求表

| ID | 需求 | 验收 |
|---|---|---|
| REL-01 | 30 条不变量（§30）每条有对应测试或 debug 断言 | 覆盖率报告 |
| REL-02 | 加载失败 → 拒绝资产 + 诊断，进程继续 | 恶意/损坏资产集 |
| REL-03 | 运行期不一致 → 降级 + 计数，不崩帧 | 故障注入 |
| REL-04 | 黄金姿势回归：≥40 组场景，姿势误差 ≤ 阈值（角度 0.5°/位移 0.5 cm） | CI 每次 PR |
| REL-05 | 确定性 D0：同场景重放 300 帧逐帧一致（含惯性化、IK、相位） | CI |
| REL-06 | 布料/发丝：同输入快照 → 同输出（含 NaN 护栏触发路径） | 单测 |
| REL-07 | 故障注入：随机注入无效查询/非法参数/坏页，系统保持可运行 | CI 夜间 |
| REL-08 | 长跑：8 小时循环播放 48 NPC，内存增长 ≤2%，无相位漂移 | 周度 |
| REL-09 | 热重载：替换资产 1000 次无泄漏、无悬挂引用、无半状态 | CI |
| REL-10 | 版本兼容：旧资产（v1/v2 格式）可加载；未知节点直通 | 兼容测试集 |
| REL-11 | 所有错误带上下文（资产/节点/tick），可定位到具体输入 | 审查 + 抽样 |
| REL-12 | 无静默降级：L4 触发必须可观测 | 遥测断言 |

### 18.4 不变量与测试的对应

不变量清单见 §30（INV-001..INV-030）。规则：**每个不变量至少一个断言点 + 一个测试**；新增不变量必须同时提交测试，否则评审拒绝（MAINT-07）。

---

## 19. 效果（FX）

### 19.1 质量矩阵（可测代理指标，M）

| 现象 | 技术 | 默认 | 代理指标（阈值 D） |
|---|---|---|---|
| 过渡跳变 | 惯性化（C1） | 开 | 转移窗口加速度 95 分位 ≤0.5 rad/s² |
| 走跑脚滑 | SyncGroup + 相位重采样 + StrideWarp | 开 | 支撑脚世界位移 ≤1 cm/帧（3 m/s 直线） |
| 脚悬空/穿地 | FootContact（作者接触 + 高度修正） | 开 | 脚底-地面间隙 ∈[−1, +2] cm |
| 落点不准 | MotionWarp | 按需 | 目标点误差 ≤5 cm |
| 瞄准僵硬/失真 | AimOffset + MeshSpace | 开 | 手/武器朝向误差 ≤1.5°（极端角度） |
| LOD 切换跳 | 姿势插值窗口 | 开 | 切换帧姿势差 ≤2°/帧 |
| 群体整齐划一 | 相位错开 + 参数抖动 | 开 | 同屏 8 实例的相位熵 ≥0.8 |
| 面部塑料感 | rig logic + 通道限速 | 开 | 通道一阶差分 95 分位 ≤0.08/帧 |
| 布料穿模 | 碰撞体代理 + backstop | 开 | 可见穿插像素 = 0（黄金帧） |
| 发丝穿刺 | 发丝-碰撞体投影 | 开 | 穿透深度 ≤0.3 cm |

### 19.2 主观质量的工程化

- 「顶级观感」不能靠主观验收：每个现象必须有**代理指标 + 黄金帧截图**，指标进 CI，截图做像素 diff（允许阈值 + 白名单）。
- 每季度做一次「盲测」：A0 场景与参考作品（同类型 3A 片段）并排，≥5 名评审，主观分 <3.5/5 视为不达标（S）。

### 19.3 需求表

| ID | 需求 | 验收 |
|---|---|---|
| FX-01 | 上述 10 项代理指标全部进自动化 | CI |
| FX-02 | 黄金帧渲染 diff：≥20 帧，平均像素差 ≤1.5%，无结构差异 | CI（GPU runner） |
| FX-03 | 惯性化不产生可见过冲（曲线峰值 ≤1.05× 初始偏移） | 曲线断言 |
| FX-04 | 1D/2D 混合空间权重归一（Σ=1±1e-5）且无负权重 | 属性测试 |
| FX-05 | Mirror 后 sync marker 相位映射正确（左右脚互换） | 单测 |
| FX-06 | 加法动画叠加顺序无关（交换律误差 ≤1e-4） | 属性测试 |
| FX-07 | 随机 10 万组参数组合不产生 NaN/翻转四元数 | 属性测试 |
| FX-08 | 接触标记与视觉接触一致（黄金帧人工标注 ≥50 例） | 人工 + 记录 |
| FX-09 | 群体相位错开在相机移动下无「同步抖动」 | 场景回归 |
| FX-10 | 面部与语音对齐误差 ≤1 tick | 音频对齐测试 |

### 19.4 低成本高收益清单（按投入排序，M 执行顺序）

1. Mesh-space 加法/瞄准（观感提升最直接）。
2. 惯性化 + 打断叠加（消除 90% 的「廉价感」）。
3. 相位同步 + Stride Warp（消除脚滑）。
4. 作者接触标记 + 高度修正（消除悬空）。
5. 群体相位错开（消除「克隆人」）。
6. 通道限速 + 微表情（面部自然度）。

---

## 20. 易维护（MAINT）

### 20.1 结构约束（M）

| ID | 约束 | 验收 |
|---|---|---|
| MAINT-01 | 一 crate 一职责；依赖单向（core ← runtime ← gpu/compat），禁止环 | `cargo tree` 断言 |
| MAINT-02 | 每 crate 顶部文档必须写：不变量、性能契约、被谁依赖、改动会破坏什么 | 文档审查 |
| MAINT-03 | 公开 API 分三级：`frozen`（破坏需 RFC）、`extension`（加不破）、`experimental`（可随时变） | API 清单文件 |
| MAINT-04 | 单位进类型名（`Tick`/`SecondsX`），禁止裸 `f32` 传时间 | 类型审查 |
| MAINT-05 | 无隐藏全局态：时钟、分配器、注册表全部注入 | 审查 + 测试可替换 |
| MAINT-06 | 破坏性变更走 RFC + 迁移指南 + 弃用周期（≥2 个 minor） | 流程 |
| MAINT-07 | 测试分类固定（unit/golden/property/fuzz/determinism/perf/integration）；关键模块行覆盖 ≥80% | CI |
| MAINT-08 | 单文件 ≤1200 行、单 crate ≤15k 行；超限必须拆分或说明 | CI 脚本 |
| MAINT-09 | lint 统一：`-D warnings`、`forbid(unsafe)`、禁 `unwrap/expect/panic`（核心） | CI |
| MAINT-10 | 冷构建时间 ≤90 s（单 crate，增量 ≤10 s） | CI 计时 |
| MAINT-11 | 观测量化：所有诊断计数有稳定名字与文档 | 文档 |
| MAINT-12 | 与 `bevy_animation` 的兼容桥有明确下线条件（§24.3） | 版本计划 |

### 20.2 为什么这些能降维护成本

- **模板/补丁**让「加功能」与「改热路径」解耦：新节点只写 `compile`，不碰执行器。
- **类型化单位**消除「秒/tick/相位」混用——这是动画系统最常见的长期缺陷来源。
- **单一时间基 + 单一 `PoseHistory`** 避免每个功能各自缓存一份历史（v0.1 的隐性扩散风险）。
- **错误模型不留 `panic`**：崩溃点变成可诊断的降级点，线上可定位。

### 20.3 代码规模预期（P，E0 后修正）

| crate | 预估行数 |
|---|---|
| `prism_anim_core`（数据/压缩/解码） | 12k |
| `prism_anim_runtime`（内核/图/状态机/post） | 15k |
| `prism_anim_ik` | 4k |
| `prism_anim_compress`（构建期烘焙工具） | 6k |
| `prism_anim_gpu` | 5k |
| `prism_anim_motion_matching` | 5k |
| `prism_anim_debug` | 4k |
| `prism_anim_compat` | 1k |
| **合计** | **≈52k** |

对照：`crates/bevy_animation` 现有 5.5k 行，但无状态机/IK/压缩/群体/面部——量级差异解释了为什么这不是「改造」而是「新建」。

---

## 21. 易拓展（EXT）

### 21.1 扩展点与稳定性（M）

| ID | 扩展点 | 稳定性 | 说明 |
|---|---|---|---|
| EXT-01 | `AnimNode`（自定义 base/post 节点） | extension | 新节点 = 新 `TYPE_ID` + `compile`；不改执行器 |
| EXT-02 | `PostOp`（程序化修正） | extension | 必须声明 `AccessSet` 与查询需求 |
| EXT-03 | `Compressor` | extension | 可替换压缩后端（ACL 式默认） |
| EXT-04 | `Matcher` | extension | Motion Matching 检索器；默认 KNN，学习式可后接 |
| EXT-05 | `QueryProvider` | extension | 物理/高度场/自定义几何源 |
| EXT-06 | `SkinningBackend` | extension | CPU/GPU/VAT/自定义 |
| EXT-07 | `Clock` | frozen | 只允许替换时钟源，不改变有理时间语义 |
| EXT-08 | `ChunkPolicy` / 分配器 | experimental | 自定义 arena 分配策略 |
| EXT-09 | 资产迁移链 | frozen | `version → version` 的显式迁移函数，禁止隐式兼容 |

### 21.2 前向兼容（M）

- 未知 `TYPE_ID` → **直通**（输入接到输出）+ 诊断，而不是加载失败。理由：新资产在旧运行时上至少能播，不阻塞内容流转。
- 未知参数类型/通道 → 忽略并计数。
- 资产版本：`magic + version + 迁移链`；新增字段用「可选块」编码（TLV），旧读者跳过。

### 21.3 插件与注册（M）

```rust
pub trait AnimPlugin {
    fn register(&self, reg: &mut AnimRegistry);  // 节点/后端/迁移
}
// 注册在启动期完成，运行期只读；注册表用稳定 id 排序保证确定性
```

- 注册表在启动后冻结（`frozen` 标志），运行期插入 = 拒绝（避免顺序不确定）。
- 节点 id 冲突在启动期报错，不静默覆盖。

### 21.4 学习式模块的接入方式（S）

- `Matcher` 与 `Compressor` 是 trait 边界，学习式实现放独立 crate，feature 关闭时不进构建、不增二进制、不引入依赖。
- 约束：学习式模块**只在 P3 内被调用**（纯函数），不得引入不可复现的随机性；推理必须在 CPU 或独立 GPU 队列，且不得回读。
- 验收：关闭 feature 的二进制体积与启动时间与基线一致（±2%）。

### 21.5 扩展验证（M）

- 提供一个 `prism_anim_example_node`（仓库内），实现一个自定义节点 + 后端替换，作为扩展回归测试；每次重构必须让它继续通过（EXT-10）。

---

## 22. 工具链与授权

「顶级」的一半是观感，另一半是**一个人改一个动作要多久**。v0.1 的工具链只有名词，这里给出可验收的闭环。

### 22.1 资产管线（M）

```
源文件(FBX/glTF) → 导入校验 → 压缩(Q0/Q1/Q2) → 打包(页) → 冒烟测试 → 产物(.prismanim)
```

| 步骤 | 必须做的事 | 失败行为 |
|---|---|---|
| 导入校验 | 骨架合法性（父子无环、无重复名、绑定姿势可逆）、上限检查（§5.1）、单位与朝向规范化、tick 化 | 拒绝导入 + 精确到轨道/帧的定位；不产生半成品 |
| 压缩 | 三档并行产出 + `error_report` | 未达档位阈值 → 构建失败（不带病上线） |
| 打包 | 4 KiB 页对齐、页 CRC、版本号、依赖清单 | 页越界/CRC 错 → 构建失败 |
| 冒烟测试 | headless 采样全时长、黄金关节抽查、NaN 扫描、耗时统计 | 任一失败 → 构建失败 |

- **可复现**：同一输入 + 同一工具版本 → 产物 hash 一致（构建工具用有序容器与固定并行归约序）。
- **增量**：按 clip 粒度缓存中间产物，改一个动作不重压全部（MAINT-10 冷构建 ≤90 s 的前提）。

### 22.2 图编辑器（M）

- 节点库按 §8 注册表生成，含端口类型、单位、默认值、文档链接；未知节点以「灰块」显示且不阻塞打开（向前兼容，EXT-01）。
- **类型检查与预算预估实时显示**：编译期错误在连线上标红，指令数/槽位数/查询数/预算占用实时给出；超预算即红（不等运行时）。
- **就地预览**：编辑器内以 headless 求值 + 视口渲染当前帧（不启完整游戏），支持拖动时间轴单帧步进。
- **参数黑板面板**：类型化参数、取值范围、当前值、被谁写（避免「谁把速度改成 0」的排查）。

### 22.3 调试器（M，排障时间的决定因素）

| 能力 | 说明 | 为什么必须有 |
|---|---|---|
| 姿势覆盖 | 骨骼/权重热力/槽位占用/关节 LOD 子集 | 一眼定位「哪个槽被覆盖」 |
| 指令流反查 | 点选关节 → 显示贡献它的指令链与权重 | 混合错乱的根因 |
| 查询可视化 | P2 射线的起点/终点/命中/失败原因 | 脚滑的第一现场 |
| 惯性化曲线 | 残差 r(x) 与速度/加速度分量分色 | 过渡「发飘」量化 |
| 压缩误差热图 | 每关节每段的实测误差与档位阈值 | 压缩「看不出来但确实糊」 |
| 预算火焰图 | P1–P7 分相耗时、每角色、每节点 | PERF 回归定位 |
| 帧捕获 | 单帧全量快照 → 离线重放（D0） | 可复现的 bug 才是 bug |

### 22.4 自动化验证（M）

- headless 模式可在无窗口 CI 跑：黄金姿势（REL-04）、确定性重放（REL-05）、预算断言（PERF-07）、黄金渲染帧（FX-02）。
- 每个 PR 必跑 G1/G2/G3/G5；夜间跑 G4/G6/G7。

### 22.5 授权与权限（S）

| 角色 | 可改 | 不可改 |
|---|---|---|
| 动画师/策划 | 图结构、参数、标记、过渡时长 | 压缩档位、指令语义、预算上限 |
| 程序 | 节点实现、指令、预算表 | 已冻结的 API 语义（需 RFC） |
| 构建机 | 产物、压缩档 | 源资产 |

- 运行时只读资产（`Arc` 共享，不可变）；编辑器写操作走「候选 → 校验 → 原子替换」（SAF-08）。
- 离线构建产物带签名与工具版本戳；加载时校验版本与签名，不符即拒绝（防「脏资产混入发布包」）。

### 22.6 学习曲线目标（D）

新人 30 分钟内完成：导入一个走-停-转身组合 → 搭 3 节点图 → 接脚贴地 → 在视口看到不滑步的成品。达不到就是工具链没做完（MAINT-12 的可用性门禁）。

---

## 23. ECS 与应用集成

### 23.1 组件（M）

| 组件 | 内容 | 归属相位 |
|---|---|---|
| `Animator` | `graph: Handle<AnimGraph>`、`state: AnimatorState`（§5.5）、`speed_ratio: Q16` | P1 读写 |
| `SkeletonRef` | `Handle<Skeleton>`、`JointLod` | P1 只读 |
| `SkinBinding` | 顶点组、palette 目标、`SkinningBackend` | P5 |
| `AnimParams` | 类型化黑板（≤256，§5.1），带 dirty bit | P1 读写 |
| `RootMotionOutput` | §9.5 的 delta + tick_span + `rejected_motion` | P4 写，控制器读 |
| `DrivenBySim` | 标记：该骨骼由布料/发丝/物理驱动，动画不得覆盖 | P4/P6 |
| `AnimLod` | 当前 LOD、滞回状态、URO 相位 | P1 |

### 23.2 系统集与顺序（M）

| Schedule | 系统集 | 约束 |
|---|---|---|
| `AnimUpdate` | 消费输入 → 参数写入 → 状态机 tick → 权重/时间推进 → plan 补丁 | 每实体一次；不得查询几何 |
| `AnimQuery` | 收集 `declare_queries` → 批量发射 → 有界等待 → 写回结果 | 有预算；超时按失败处理 |
| `AnimEvaluate` | 逐角色求值 → 写 `PoseSlot` 池 | 纯函数；并行 |
| `AnimResolve` | root motion 提交 → 写 `Transform` → 回调钩子 | **唯一**写骨骼 Transform 的地方 |
| `AnimDeform` | palette 上传 / GPU dispatch | 只读 pose |
| `AnimSimulate` | 布料/发丝步进（读 palette） | 不回写骨骼 |
| `AnimPresent` | 提取到渲染 | 只读 |

- **单一写者规则**：`Transform`（骨骼）只由 `AnimResolve` 写；其他系统必须经 `DrivenBySim`/`rejected` 标记间接影响。违反者在 debug 下 panic（开发期）并计数（发布期）。
- **变更检测友好**：`AnimatorState` 用 `bypass_change_detection` 做内部推进，避免每帧 `Changed` 抖动引发下游重算（这是 ECS 引擎的经典性能陷阱）。

### 23.3 与角色控制器的双向契约（M）

```
CCT ──(期望速度/朝向/状态)──> Animator
Animator ──(RootMotionOutput)──> CCT（位移/偏航、tick_span、rejected_motion）
```
- 时序：同一帧内 CCT 先算意图 → Animator P1–P4 → CCT 应用 RootMotionOutput → 物理。禁止跨帧（会引入 1 帧滞后与「踩空」）。
- 被拒位移（撞墙/台阶）记 `rejected_motion`，动画侧据此保留 root 残差到下一帧（§7.5），避免「贴墙原地跑步」。

### 23.4 与布料/发丝/渲染（M）

- 布料读 palette（P4 之后），不回写；`DrivenBySim` 骨骼在 P4 被跳过。
- 发丝读头部/躯干碰撞体变换，碰撞体由 P4 输出。
- 渲染只消费 palette buffer（CPU）或骨骼纹理（GPU）；动画不直接碰渲染资源。

### 23.5 无并行时的回退（S）

无 job 系统时全串行，预算按 T1 目标 ÷ 4 降级（L2），保证「至少能跑」。降级必须显式记录（诊断面板显示当前降级级别与原因）。

---

### 23.6 与 gameplay 的契约（M）

- 能力（Ability）→ `MontagePlayer` 命令（play/jump/stop），命令在 P0 前提交、P1 生效（与 `prism_gameplay_design_zh.md` §41 的「能力→蒙太奇」对齐）。
- `NotifyKind::Gameplay` 走权威路径，随 `prism_network_design_zh.md` 的快照/重放传输；`Cosmetic` 不上网络。
- 位移权威：能力若移动角色，必须经 CCT，不得直接改骨骼 `Transform`（INV-017）。
- 命中判定 = `ContactMarker` 窗口 + gameplay 自己的碰撞查询；动画不参与判定，只提供时序与姿势。

---
## 24. Crate 布局与命名

### 24.1 布局（M）

| crate | 职责 | 估算行数 | 依赖 | 稳定性 |
|---|---|---|---|---|
| `prism_anim_core` | 数据模型、时间基、图与节点定义、指令定义、错误类型 | 8,000 | 仅 `prism_math`/`prism_asset` | frozen |
| `prism_anim_runtime` | 求值内核、调度、组件与系统、LOD/URO、降级 | 10,000 | core + ECS + `prism_tasks` | frozen |
| `prism_anim_compress` | 编解码、误差报告、构建管线 | 6,000 | core | frozen（位流版本化） |
| `prism_anim_ik` | 纯函数后处理算子（TwoBone/FABRIK/LookAt/FootContact/Warp） | 5,000 | core + math | frozen |
| `prism_anim_facial` | blendshape/rig logic/lipsync/jaw | 5,000 | core | extension |
| `prism_anim_gpu` | WGSL 采样/蒙皮/VAT + CPU 侧镜像 | 4,000 + shader | core + render | extension |
| `prism_anim_motion_matching` | 特征、索引、KNN 检索（可选 feature） | 6,000 | core | experimental |
| `prism_anim_authoring` | 编辑器侧：图编辑、压缩预览、校验（editor only） | 8,000 | core + compress | extension |
| `prism_anim_debug` | 覆盖层、内省、火焰图、帧捕获 | 3,000 | runtime | extension |
| `prism_anim_compat` | `bevy_animation` 单向桥（过渡期） | 1,500 | core + `bevy_animation` | experimental |

合计 ≈ 56,500 行（与 MAINT-08 的规模上限一致），不含测试与 shader。

### 24.2 依赖 DAG（M）

```
prism_math ─┐
prism_asset ┼─> prism_anim_core ─┬─> prism_anim_runtime ─┬─> prism_anim_debug
            │                    ├─> prism_anim_compress │
            │                    ├─> prism_anim_ik ──────┤
            │                    ├─> prism_anim_facial ──┤
            │                    └─> prism_anim_gpu ─────┘
prism_ecs ─┬─> prism_anim_runtime
prism_tasks┘
```
- **无环**，方向单一（code → runtime → 表现/工具）；CI 用 `cargo-deny`/自研脚本检查（MAINT-01）。
- `core` 不依赖 ECS/渲染，保证可独立测试与可被工具复用。

### 24.3 与仓库既有命名的关系（M）

- 全部用 `prism_anim_*`；**不**沿用 v0.1 §20 的 `bevy_animation` 命名（与 `pkg/prism_*` 冲突，且会误导「这就是 Bevy 那套」）。
- 现有 `crates/bevy_animation`（5,482 行）**不改**；通过 `prism_anim_compat` 单向桥接（compat 依赖它，不是它依赖 compat），确保上游可独立升级。
- `pkg/prism_ui_anim` 的曲线/Spring 只复用为**编辑期**数据与 UI 缓动，不进运行时求值路径（避免两套时间基混用）。

### 24.4 compat 下线条件（S）

同时满足才可删 `prism_anim_compat`：①全部资产迁完（校验工具显示 0 引用）；②连续 2 个 minor 版本无新增使用；③文档与示例已改；④有回滚方案。删除前打 tag 并保留一个 LTS 分支的既有实现。

---

## 25. 质量门禁与验收矩阵

### 25.1 门禁定义（M）

| 门 | 内容 | 触发 | 失败后果 | 时间预算 |
|---|---|---|---|---|
| **G1** | 单元 + 属性测试（含 §30 不变量断言） | 每 PR | 阻塞合并 | ≤ 3 min |
| **G2** | 黄金姿势 + 黄金渲染帧 | 每 PR | 阻塞合并 | ≤ 8 min（GPU runner） |
| **G3** | Fuzz（5 目标） | 夜间 | 阻塞发布 | 10 min/目标 |
| **G4** | 确定性重放（300 帧/PR；3,000 帧夜间） | 每 PR + 夜间 | 阻塞 | ≤ 5 min |
| **G5** | 性能基准（criterion，回归 >5% 失败） | 每 PR（专用 runner） | 阻塞合并 | ≤ 10 min |
| **G6** | 集成 + GPU/CPU parity | 夜间 + 发布前 | 阻塞发布 | ≤ 30 min |
| **G7** | 安全（恶意资产集 + 依赖审计） | 夜间 | 阻塞发布 | ≤ 15 min |
| **G8** | 文档/API 清单/迁移指南 | 发布前 | 阻塞发布 | 人工 |

### 25.2 六轴 × 门禁覆盖矩阵（M）

● 必须通过　○ 建议覆盖

| 需求族 | G1 | G2 | G3 | G4 | G5 | G6 | G7 | G8 |
|---|---|---|---|---|---|---|---|---|
| 铁律 L1–L8（§2） | ● | ○ |  | ● | ○ | ● | ○ | ● |
| SAF-01–16（安全） | ● |  | ● |  |  | ○ | ● | ○ |
| PERF-01–12（性能） | ○ |  |  |  | ● | ● |  | ○ |
| REL-01–12（可靠性） | ● | ● | ● | ● |  | ● | ● | ○ |
| FX-01–10（效果） | ○ | ● |  |  |  | ● |  | ○ |
| MAINT-01–12（易维护） | ● |  |  |  | ● |  |  | ● |
| EXT-01–10（易拓展） | ● |  | ○ | ○ |  | ○ |  | ● |
| INV-001–030（不变量） | ● |  | ● | ● |  | ○ |  | ○ |

### 25.3 六轴硬指标（发布前必须全部达成，D 级）

| 轴 | 硬指标（摘要） | 测量方式 |
|---|---|---|
| **安全** | 恶意资产集 100% 被拒或安全降级、0 越界/0 panic/0 OOM；fuzz 10 min × 5 目标无崩溃 | G7 + fuzz 报告 |
| **性能** | T0 动画 2.10 ms（±30%）；稳态 0 分配；1000 VAT 实例 ≤0.8 ms CPU；p99 ≤1.5× 中位 | G5 + 帧分析 |
| **可靠性** | 8 h 长跑内存 ≤+2%、无相位漂移；D0 重放 3,000 帧一致；降级/恢复无抖振 | G4 + 周度长跑 |
| **效果** | 脚滑 ≤1 cm/帧、脚间隙 [−1,+2] cm、落点 ≤5 cm、瞄准 ≤1.5°、LOD ≤2°/帧、黄金帧像素差 ≤1.5% | G2 + FX 面板 |
| **易维护** | 依赖无环、单 crate ≤15k 行、关键模块覆盖 ≥80%、冷构建 ≤90 s | G1 + G8 + CI 脚本 |
| **易拓展** | 新增节点/后端不改执行器；未知节点直通；示例扩展 crate 通过回归 | G1 + 扩展测试 |

任一项未达 → **不发布**（不是「已知问题」）。

### 25.4 目标场景 A0 验收（M）

| 指标 | 目标 | 判据 |
|---|---|---|
| 帧时间 | 16.6 ms（60 fps） | T0 机器，1080p |
| 动画总量 | ≤2.10 ms | 分相火焰图 |
| 主角（含 IK/形变驱动） | ≤0.12 ms | 单角色剖析 |
| 48 NPC（混合 LOD + URO） | ≤0.90 ms | 群体场景 |
| 布料（2 套） | ≤1.50 ms GPU | GPU 计时 |
| 发丝（4 缕） | ≤1.00 ms GPU | GPU 计时 |
| 视觉 | 脚不滑、不悬空、转身不跳、群体不同步 | 人工盲评 ≥5 人，评分 ≥4/5 |

---

## 26. 路线图（E0–E9）

前提：3 名引擎程序 + 1 名动画技术美术 + 1 名工具/编辑器，按序推进；每周一次可在真机运行的 demo（不攒大招）。

| 阶段 | 周期 | 交付 | 退出条件（数值） |
|---|---|---|---|
| **E0 基准与骨架** | 2 周 | 测 `bevy_animation` 基线、冻结预算表、建 10 个 crate 空壳、CI 门禁 G1/G4/G5 先行 | 空跑预算测量可复现；G1/G5 在 CI 生效 |
| **E1 单角色纵切** | 4 周 | 骨架/clip/压缩 Q1/采样/CPU 蒙皮/LOD0/时间基 | 黄金姿势 40 组通过；主角 ≤0.12 ms；解码 ≥200 万关节帧/s |
| **E2 图与状态机** | 4 周 | 节点注册/编译/模板补丁/参数/状态机/惯性化 | 3 状态切换 FX-03 通过；重编译 ≤8 次/帧 |
| **E3 移动同步** | 3 周 | sync marker/相位/stride warp/chooser/1D2D 混合 | 脚滑 ≤1 cm/帧；`cursor_hit_rate` ≥95% |
| **E4 查询与 IK** | 4 周 | P2 查询/TwoBone/FootContact/ContactIK/Aim/LookAt/Warp | 脚间隙 [−1,+2] cm；落点 ≤5 cm；查询 ≤4 射线/角色 |
| **E5 形变与二次运动** | 4 周 | blendshape/cloth 契约/hair 契约/`DrivenBySim`/NaN 闸门 | 布料零回写；护栏触发路径可测；预算达 §10.5 |
| **E6 面部** | 3 周 | Rig logic/lipsync/jaw/eye/correctives | 口型 ≤1 tick；面部 ≤0.25 ms CPU + 0.2 ms GPU |
| **E7 GPU 与群体** | 5 周 | GPU 采样/蒙皮/VAT/1000 实例/parity 测试 | 1000 实例 ≤0.8 ms CPU；CPU/GPU parity |
| **E8 压缩上线** | 3 周 | 误差驱动分段/Q0-Q2/重定向/流式页 | Q1 误差达标；构建吞吐 ≥30 s/s；重定向 ≤0.05 ms |
| **E9 工具与网络** | 5 周 | 图编辑器/调试器/帧捕获/快照回滚/MM（可选） | 新人 30 分钟上手门禁；回滚重放 D0 一致 |

合计 ≈ 37 周（≈ 9 个月）到「A0 场景全指标达标」。**E9 的 MM 可整体延后**，不阻塞主线。

### 26.1 阶段间的硬依赖（M）

E1 → E2 → E3 → E4 串行（每一环的输出是下一环的输入）；E5 可与 E4 并行（接口在 E1 冻结）；E6 依赖 E5 的 blendshape；E7 依赖 E3（URO 与 PoseHistory）；E8 依赖 E1（位流）可并行推进；E9 依赖 E4–E7。

---

## 27. 风险登记册

| ID | 风险 | 触发信号 | 影响 | 缓解 |
|---|---|---|---|---|
| R-01 | 跨平台确定性要求升级 | 出现「客户端预测不一致」事故 | 需 D1 定点，−15% 性能 | 默认 D0 + 服务端权威；D1 作为可选 feature 提前留接口（EXT-07） |
| R-02 | CPU/GPU 采样语义漂移 | parity 测试偶发失败 | 观感分层、难以定位 | 同源位流 + 每晚 parity；GPU 侧只换实现不换量化边界 |
| R-03 | 极端动作压缩误差超标 | 快速旋转/特写被退回 | 上线延期 | 自适应段长 + Q0 特写档 + 构建期即失败（不带到线上） |
| R-04 | 查询预算被 48 NPC 打满 | P2 耗时尖峰、脚仍悬空 | 脚滑/悬空观感 | 作者接触标记为权威（§9.3）；非近景不做 two_pass；超预算即失败并计数 |
| R-05 | 布料驱动骨骼抖动 | `DrivenBySim` 帧间跳变 | 画面抖动 | 阻尼 + 锁定策略 + 只在 tick 边界切换；黄金帧回归 |
| R-06 | 工具链拖慢迭代 | 改一个动作 >10 分钟看到效果 | 团队产能 | headless 增量预览；E9 上手门禁倒逼 |
| R-07 | 范围蔓延（面部/MM 越做越大） | 阶段延期 >30% | 主线被拖 | §28 明确不做清单 + feature gate + 每阶段硬退出条件 |
| R-08 | 与 `bevy_animation` 双轨分裂 | 两套 bug 各自修 | 维护翻倍 | compat 单向，不 fork 上游；下线条件明确（§24.4） |
| R-09 | 团队学习曲线 | 只有 1 人能改图 | 单点依赖 | 示例 + 30 分钟上手 + 文档即测试 |
| R-10 | 资产体积膨胀 | 存储/带宽超预算 | 加载变慢 | 三档压缩 + 流式页 + LRU 驱逐（SAF-11） |

---

## 28. 明确不做（与不做的理由）

把「不做」写清楚，比写清楚「做」更能防止范围蔓延。

| 不做 | 理由 | 替代/边界 |
|---|---|---|
| 神经网络动作生成/learned motion matching 进默认构建 | 数据与调试成本高、不可解释、与 D0 确定性冲突；团队无训练管线 | 保持 `Matcher`/`Compressor` 扩展点，实验性 crate 可选，不进默认 feature |
| 完整动力学 IK（全解算/多链耦合） | 迭代次数不可控、性能不确定、观感未必更好 | 解析 TwoBone + 有界迭代 FABRIK（≤8 次）+ 后处理修正 |
| 肌肉/软体模拟 | 属物理与布料域，动画不该重复实现 | 交 `prism_render_architecture::cloth` 与物理，动画只给驱动与骨架 |
| 布料/发丝回写骨骼 | 会引入反馈环与不确定性 | `DrivenBySim` 单向：动画不写被驱动骨骼 |
| GPU 结果回读驱动 gameplay | 延迟 + 不确定性 + 破坏 D0 | GPU 只做表现（L1） |
| 跨版本确定性 | 版本间数值实现必然变化 | D2 明确不承诺；回放兼容测试替代 |
| 运行时动作合成（程序化跑步/攀爬生成） | 质量不可控、验证成本高 | 走 Motion Matching 或人工资产 |
| 面部 FACS 全解算 | 成本高、风格化项目收益低 | 通道驱动 + corrective + 作者曲线 |
| 脚本化节点（运行时用户脚本） | 安全面爆炸、性能不可控 | 扩展点走编译期注册（Rust trait）；如需脚本，后续独立 wasm 沙箱 crate |
| 通用 DCC 内置（建模/绑定工具） | 不做工具链全家桶 | 导出管线 + 校验，不抢 DCC 的活 |
| 自研压缩容器格式（无必要） | 已有 ACL 式方案足够 | 复用成熟思路，位流版本化（EXT-09） |

---

## 29. 扩展点清单

### 29.1 扩展点表（M）

| 扩展点 | 机制 | 稳定性 | 典型用途 |
|---|---|---|---|
| `AnimNode` | 新 `TYPE_ID` + `compile` + `pins` | extension | 自定义混合/采样/重定向节点 |
| `PostOp` | `AccessSet` + 查询声明 + 有界迭代 | extension | 新 IK、约束、程序化修正 |
| `Compressor` | 后端 trait（编码/解码/误差） | extension | 换压缩算法、专用档位 |
| `Matcher` | 特征 + 索引 + 检索 | extension | 换 KNN、分层检索 |
| `QueryProvider` | 几何查询源 | extension | 高度场、导航网格、自定义碰撞 |
| `SkinningBackend` | CPU/GPU/VAT 实现 | extension | 新蒙皮路径 |
| `Clock` | 时钟源 | frozen | 固定步长、回放、调试 |
| `ChunkPolicy`/分配器 | arena 策略 | experimental | 特殊内存布局 |
| 资产迁移 | `version → version` 函数 | frozen | 格式升级 |
| 诊断计数 | 稳定命名 + 文档 | extension | 新观测点 |

### 29.2 加一个节点（五步检查单，M）

1. 实现 `AnimNode`：`TYPE_ID`（全局唯一、永不复用）、`pins`、`update`（P1，只读参数）、`compile`（生成指令）、可选 `declare_queries`。
2. 在 `compile` 里做全部校验（端口类型、上限、预算），**不要**留到运行时。
3. 若需要 pose 几何信息：只能通过 `declare_queries` 声明，不得在 `update` 里查询（L4）。
4. 加单测 + 属性测试（权重归一/无 NaN/交换律如适用）+ 黄金姿势用例。
5. 注册进示例扩展 crate，跑 G1/G2；不改执行器、不改指令集。

### 29.3 加一个压缩后端（四步，M）

1. 实现 `Compressor` 的 encode/decode/`error_report`。
2. 解码器必须是有界流读取器（SAF-01）且 0 分配（PERF-01）。
3. CPU/GPU 双实现或声明「GPU 不支持」（必须显式，不能静默降级）。
4. 加入 fuzz 目标（SAF-12）与 parity 测试（G6）。

### 29.4 前向兼容规则（M）

- 未知 `TYPE_ID` → 直通 + 诊断（EXT-01），绝不加载失败。
- 未知参数/通道 → 忽略 + 计数。
- 新字段用 TLV 可选块，旧读者跳过（EXT-09 迁移链）。
- 注册表在启动后**冻结**（禁止运行时注册，避免不确定顺序）。

---

## 30. 不变量清单（INV-001 – INV-030）

每条至少一个 debug 断言点 + 一个测试（REL-01）。违反即 bug，不是「降级处理」。

### 30.1 时间（INV-001 – 004）

- **INV-001** 任何采样输入来自 `AnimTime`；运行时不读墙钟。
- **INV-002** 单 tick 内时间不倒退（回滚是显式操作，不是隐式）。
- **INV-003** 相位 ∈ `[0,1)`，有理表示 `den > 0`。
- **INV-004** 同 tick + 同输入 + 同资产 → 同输出（纯函数性）。

### 30.2 数据与求值（INV-005 – 011）

- **INV-005** 指令流内每个 `PoseSlot` 只被写一次（SSA）。
- **INV-006** 槽位生命周期不超过一次 Evaluate。
- **INV-007** 线性/掩码混合权重和为 1 ± 1e-5；加法不参与归一。
- **INV-008** 掩码权重 ∈ `[0,1]`。
- **INV-009** 输出四元数单位长度 ±1e-4，输出前归一。
- **INV-010** 无 NaN/Inf 进入 pose（三处闸门，SAF-05）。
- **INV-011** 关节索引 < `joint_count` 且父链可回溯到根。

### 30.3 结构与预算（INV-012 – 016）

- **INV-012** 指令 ≤65,536，槽位 ≤64，图节点 ≤4,096。
- **INV-013** 图无环；状态机转移是显式反馈边，不计入环。
- **INV-014** 图深度 ≤64，表达式深度 ≤32。
- **INV-015** 每角色每帧最多一次状态机转移。
- **INV-016** 每 tick 至多应用一次 root motion。

### 30.4 相位与所有权（INV-017 – 020）

- **INV-017** 骨骼 `Transform` 只由 P4 写；其他系统写入即违规。
- **INV-018** `DrivenBySim` 骨骼永不被动画写。
- **INV-019** 查询数 ≤64/角色；查询失败必须显式（`alpha=0` + 计数），不得静默成功。
- **INV-020** 查询不得越过本帧预算；超预算按失败处理。

### 30.5 资源与资产（INV-021 – 025）

- **INV-021** 解码每次读取前校验剩余长度（不越界）。
- **INV-022** 页 CRC 通过才使用。
- **INV-023** 运行时不得修改加载后的动画数据（不可变）。
- **INV-024** 可见资产总是完整版本（原子安装）。
- **INV-025** 内存超限按 LRU 驱逐，不无限增长。

### 30.6 错误与可观测（INV-026 – 030）

- **INV-026** 所有错误路径返回 `Result` 或降级，绝不 `panic`。
- **INV-027** 诊断计数单调（除显式 reset）。
- **INV-028** 组件内部推进不触发外部变更检测（防抖动）。
- **INV-029** 稳态每帧堆分配为 0。
- **INV-030** 同一非法资产在所有端**同点失败**（加载期拒绝，SAF-15）。

---

## 31. 与 v0.1 的破坏性差异

| # | v0.1 | 1.0 | 性质与原因 |
|---|---|---|---|
| 1 | crate 名为 `bevy_animation`/沿用上游 | `prism_anim_*` 十个 crate（§24） | **破坏**：与 `pkg/prism_*` 命名冲突，且会误导「就是 Bevy 那套」 |
| 2 | 「同输入多端 bit 级一致」为无条件承诺 | 分 D0/D1/D2，跨平台需 `fixed_point` feature 且 −15% 性能（§15.1） | **破坏**：f32 + 可变宽 SIMD + 浮点比较驱动 IK，原承诺不可兑现 |
| 3 | 每帧在 Update 相重编译指令流 | `PlanTemplate + PlanPatch` 两段式，结构不变不重编译（§6.1） | **破坏**：原方案每帧编译开销不可接受 |
| 4 | 无 `PoseHistory` | 新增 4 深度环形缓冲，为惯性化/URO/LOD 的**唯一**速度来源（§5.3） | **新增**：缺它则速度靠重算旧图，成本翻倍 |
| 5 | 依赖 pose 的查询放在 Update 相 | 新增独立 P2 查询相 + 作者 `ContactMarker` 为权威（§3.2、§9.3） | **破坏**：两相模型下 Update 拿不到混合后 pose，原设计自相矛盾 |
| 6 | 游标 O(1) 摊销无失效条件 | 明确 5 类失效事件 + 回退二分 + `cursor_hit_rate` 指标（§13.4） | **破坏**：与相位重采样/URO 降频互斥，原说法不成立 |
| 7 | 加法动画写 `clip − RefPose` | 旋转走四元数增量 `q_ref⁻¹ * q_add`，基为 `q_base * (…)`（§6.2） | **修正**：四元数不能相减 |
| 8 | 惯性化只有名词 | 模型空间偏移 + 6x⁵−15x⁴+10x³ 衰减 + 速度项、C1/C2 明确、打断叠加、自适时长（§7） | **新增**：这是「不廉价」的核心，必须给出可实现的数学 |
| 9 | 性能验收写「待 P1/P7 标定」 | 给出 T0 分相预算表 + CI 门禁 + 反模式清单（§17） | **破坏**：自我引用的验收等于没有验收 |
| 10 | 无面部、无形变、无 GPU 群体 | 面部（§11）、blendshape（§10.2）、GPU 三路径 + VAT（§12） | **新增**：2025 之后的生产级必备 |
| 11 | 与既有布料/发丝/物理无契约 | `DrivenBySim` 单向所有权表 + P4→P6 相位契约（§10.2） | **新增**：仓库已有 15,743 行 XPBD 布料，不接就是重复造 |
| 12 | 混合仅局部空间 | 新增 `BlendMeshSpace` 指令与成本模型（§6.2） | **新增**：瞄准/持物必须 mesh space |
| 13 | 无安全章节 | SAF-01–16 + 攻击面 + fuzz 目标（§16） | **新增**：运行时吃外部资产，必须有威胁模型 |
| 14 | 无降级策略 | 降级阶梯 L0–L4 + 滞回 + 可观测（§18.2） | **新增**：「不停帧」需要具体机制 |
| 15 | BlendSpace 为默认推荐 | 标注 legacy，新内容优先 Chooser/MM（§8.3） | **修正**：BlendSpace 相位不同步，长距离移动会滑 |
| 16 | 压缩只有「压缩」名词 | 三档误差保证 + 误差驱动分段位宽搜索 + 构建期不合格即失败（§13） | **新增**：压缩质量必须可测 |
| 17 | 无工具链细节 | 管线/编辑器/调试器/权限/上手门禁（§22） | **新增**：迭代速度是「顶级」的一半 |
| 18 | 无路线图与风险 | E0–E9 + 退出条件 + 风险登记册（§26、§27） | **新增**：不可执行的设计等于没有设计 |
| 19 | 无 `prism_anim_runtime` 名字 | 明确给出，对齐 `prism_engine_component_gap_zh.md:118` 的期待 | **修正**：缺口文档已期待该 crate 名 |
| 20 | 无「不做」清单 | §28 明确 11 项不做及其理由 | **新增**：防范围蔓延 |

| 21 | 只有 `AnimEvent`，无蒙太奇/槽位/通知 | 新增 Slot/Montage/Section/Notify 与 Gameplay/Cosmetic 语义分级（§8.6） | **新增**：战斗「出招帧」需要精确帧触发与网络重放 |

**升级影响**：任何按 v0.1 命名或按「跨端 bit 级」写测试的代码/文档需同步修改；旧资产（若已存在）走 §24.4 的迁移路径。

---

## 32. 术语表

| 术语 | 含义 | 出处 |
|---|---|---|
| **AnimTime** | `{tick, num, den}` 有理时间，动画的唯一时间输入 | §4.1 |
| **相位（phase）** | 归一化播放进度 ∈[0,1)，有理表示 | §4.2 |
| **SyncMarker** | 动作内的相位锚点（如左脚落地），用于跨动作对齐 | §8.4 |
| **ContactMarker** | 作者标注的接触窗口（脚/手/武器），P2 查询的权威时序 | §9.3 |
| **PoseSlot** | 指令流中的 SSA 姿势缓冲区槽位 | §5.3 |
| **PlanTemplate / PlanPatch** | 结构化的指令流模板 + 每帧参数补丁 | §6.1 |
| **指令（Instr）** | 求值内核的 12 种基元操作之一 | §6.2 |
| **惯性化（Inertialization）** | 用位置/速度残差衰减替代 crossfade 的过渡技术 | §7 |
| **模型空间偏移** | 过渡残差 `D = M_old * M_new⁻¹`，逐帧衰减后回局部空间 | §7.3 |
| **Mesh-space 混合** | 在模型空间做混合/加法，用于瞄准与持物 | §6.6 |
| **Additive（加法动画）** | 相对参考姿势的增量，可叠加到任意基姿势 | §6.5 |
| **Chooser** | 参数表驱动的动作选择，替代线性混合空间 | §8.3 |
| **URO** | Update Rate Optimization，按 LOD 降频求值 | §12.4 |
| **VAT** | Vertex Animation Texture，群体预烘焙顶点动画 | §12.2 |
| **palette** | 蒙皮矩阵调色板（CPU 上传或 GPU 纹理） | §12.3 |
| **DrivenBySim** | 标记「该骨骼由布料/物理驱动，动画不得写」 | §10.2 |
| **Slot / Montage / Section** | 槽位节点 / 蒙太奇片段 / 片段内分段，供 gameplay 插入与跳转 | §8.6 |
| **Notify** | 精确 tick 触发、带游戏语义并参与重放的通知（区别于表现性 `AnimEvent`） | §8.6 |
| **降级阶梯（L0–L4）** | 按预算/错误逐级降质量、绝不停帧的策略 | §18.2 |
| **黄金姿势/黄金帧** | 回归测试的基准输出（关节角或渲染图） | §25.1 |
| **D0/D1/D2** | 确定性分级（同平台 bit / 跨平台定点 / 不承诺） | §15.1 |
| **M/S/D/P** | 需求强度标注（必须/应当/设计目标/暂定） | §1.3 |
| **Rig logic** | 面部由表达式图驱动的驱动通道系统 | §11.2 |
| **corrective** | 按姿势触发的修正 blendshape | §11.1 |
| **rejected_motion** | 被控制器拒绝的根位移，需保留到后续帧消化 | §9.5 |
| **cursor** | 采样缓存的单调查找游标（带失效条件） | §13.4 |
| **parity** | CPU 与 GPU 实现的语义一致性测试 | §25.1（G6） |

---

## 结语：这份文档的验收边界

本文档做到「可执行、可验收、可拒绝」三件事：每条需求有 ID，每个 ID 有门禁，每个门禁有数值。它**不**保证实现一定达标——那是 E0–E9 的事；它保证的是：**如果有人做出一个不达标的实现，团队能在合并前知道，而不是在上线后知道。**

三条最容易被忽略、也最能决定成败的：

1. **查询与求值的分离**（§3.2、§9.3）。几乎所有「脚滑/悬空/手穿模」都源于把几何查询塞进求值路径；作者标记为权威是唯一能同时满足确定性与观感的做法。
2. **惯性化 + 打断叠加**（§7）。它决定「看起来贵不贵」，且成本极低，必须在 E2 就到位。
3. **模板/补丁与 0 分配**（§6.1、§17.2）。它们决定 48 个 NPC 时还剩多少预算给布料与发丝。

> 变更记录
> - 1.0（2026-12-31）：破坏性重写，取代 v0.1（2026-10-10，515 行）。新增 §7 惯性化数学、§8.6 蒙太奇/槽位/通知、§9 查询契约、§10 形变与物理耦合、§11 面部、§12 GPU/群体、§13 压缩算法、§16–§21 六轴需求（SAF/PERF/REL/FX/MAINT/EXT 共 72 条）、§22–§29 工具/集成/门禁/路线图/风险/边界、§30 三十条不变量；修正跨端确定性、每帧重编译、Additive 语义、游标摊销、BlendSpace 定位等 20 处。
> - 0.1（2026-10-10）：概念版，515 行，无实现。
