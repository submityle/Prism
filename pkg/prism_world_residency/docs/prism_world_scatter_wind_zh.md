# World CPU 散布风与交互

日期：2026-12-30

## 权威与用途

`prism_world_residency::ScatterWindField` / `pose_scatter_instances` 是既有散布输出上的 CPU 派生渲染姿态层：输入是作者风场参数、姿态上限与实例刚性参数，输出是逐实例的倾斜与弯曲偏移。它不引入第二份 scene 真相、持久对象身份、编辑器状态或随机状态；`ScatterPoint` 的 key 与 `position_mm` 仍是唯一来源身份，风与交互只产生可重算的派生姿态。本切片是 M4「风与交互」的 CPU 确定性交付，不做 GPU/渲染接线，也不替代 `ScatterBrushIndex`、`ScatterDensityField` 或 `ScatterDeletion`。

风场不改变散布算法版本、candidate rank、密度选取、最小距离或输出缓存身份。完整输入（含零振幅、零阵风、零湍流、低于地面的实例等 inactive 输入）由 `ScatterWindCacheKey` 按值保留，数组顺序与分配地址不进入语义缓存键；实例切片顺序同样不进入键，输出按 `ScatterCandidateKey` 词典序稳定排序。

## 采样与合成顺序

风场全整数定点：方向为 `[i32; 2]` 的 XZ 毫米向量（内部归一化为 UNORM16），风速为 `u32` 毫米/秒，湍流为 Q16 value noise，时间参数是整数毫秒 `time_ms: u64`。没有 `f32`/`f64`、没有 `std` 随机、没有平台浮点顺序依赖，因此同参数重放逐位一致。噪声由 PCG 哈希在三维格点上做三线性插值，每个通道每帧 8 个角点，双帧插值得到时间演化；两个水平通道使用互不相同的哈希常量。阵风是沿风向每周期一个波长的周期包络，所以阵风锋面扫过场而不是全场同相位脉动。

采样顺序固定为：零最大风速短路 → 高度斜坡（地面及以下为 `0`）→ 阵风包络 → 湍流噪声 → 各分量 `+ base` 后夹到非负 → 乘高度斜坡 → 按方向投影到世界毫米/秒 → 由与 `max_speed_mm_s` 的比值得到 UNORM16 `strength01`。`max_speed_mm_s = base + |gust| + |turbulence|` 是保守上界，`strength01` 因此始终有意义：全速为 `65535`，静止为 `0`。

姿态合成是纯整数三角近似：`tilt_milli_deg` 是 XZ 平面倾斜向量，其长度是倾角、方向是倒伏方向；`bend_offset_mm` 由倾角与杠杆臂 `height_mm` 经 `height × sin(tilt)` 得到（`MILLI_DEGREES_PER_RADIAN = 57 296`）。负荷先按 `compliance01` 缩放到 UNORM16，再乘质量因子 `reference_mass_g × Q16 / (reference_mass_g + mass_g)`，所以更重更硬、更软更轻的判断是单调的而非经验曲线。倾斜先按配置上限做向量夹紧，弯曲再按 `max_bend_mm` 夹紧一次，`combined` 只夹紧一次、不逐层重复投影。

## 姿态层与撤销基线

`ScatterWindInstancePose` 同时保留三层：`wind` 是风场基线，`interaction` 是笔刷/碰撞叠加，`combined` 是二者合并并夹紧后的结果。三层同构、可直接按值比较；这不是为回放缓存多份样本，而是让撤销成为一次赋值：`clear_interactions()` 把 `combined` 恢复为 `wind` 并清空缓存键中的交互集合，结果与施加前逐位相等，不需要第二次风场采样、第二份实例缓冲或反解算。

三个姿态层都不是旋转矩阵、骨骼姿势或物理形变求解；它们只在原点上叠加一个位移偏移，不重算碰撞、法线、包围盒或阴影。调用方若需真实碰撞或柔体求解，仍应在自己的物理层完成，本接口不承诺姿态的可渲染正确性。

## 交互与撤销

`ScatterInteraction` 描述一次球或胶囊的笔刷/碰撞：稳定 `id`、世界毫米体积、UNORM16 `strength01` 和时间戳。`ScatterInteractionSet` 在构造时按 `id` 升序规范化并拒绝重复 `id`，因此合成结果与调用方 Vec 顺序无关；这与 `ScatterBrushIndex` 的 canonical index 排序是同一原则。体积衰减按到最近点（胶囊投影到线段）的线性 falloff 计算，推出方向是水平径向；正好落在轴线上时固定为 `+X` 以保持确定性。

对每个实例只遍历已提供集合一次：命中则累加权重并饱和在 `u16::MAX`，未命中直接跳过。因此交互是严格局部的：落在所有体积之外的实例，其 `interaction` 逐位为 `still()`、`combined` 与 `wind` 逐位相等。交互层与 `ScatterBrushIndex`/`ScatterPoint` 的协同方式是共享同一实例 key 与位置，不修改它们，也不把交互结果写回散布输出本身。

## 显式资源与工作预算

`ScatterWindBudget` 分别限制：实例数、姿态载荷字节、单实例 work、总 work、交互条数、交互 work。生成路径在分配前检查实例数与 `count × size_of::<ScatterWindInstancePose>()` 的 checked 字节数，并把 `instances × POSE_WORK_PER_INSTANCE` 与总预算比较；交互路径在写入任何实例前预检 `instances × (interactions + 1)`。全部超限返回结构化 `ScatterWindError`，整体拒绝请求，不返回截断前缀、不静默丢弃、不 panic。

`POSE_WORK_PER_INSTANCE = 32` 是逻辑工作单位（一次采样、一次归一化、一次夹紧与三次乘法量级），不是 CPU 指令或毫秒承诺；排序比较、整数乘除与分支未逐条计费。`instance_samples` 与 `pose_work` 报告实际逻辑工作，便于上层把风姿态接入既有 residency/QoS 预算。

热路径（`sample`、`pose_scatter_instances` 的逐实例循环、`apply_interactions` 的逐实例循环）不分配：输出 Vec 一次预留，采样与合成只用栈上定长数组与 `Copy` 值。构造入口的可失败分配只在输出 Vec 上发生，分配失败映射为 `AllocationFailed` 而不是 abort。crate 是 `no_std` + `alloc`，本文件不新增依赖、不使用 `unsafe`、不 `println!`；错误全部是带字段的值，由调用方决定记录方式。

## 复现入口

```sh
CARGO_TARGET_DIR=/private/tmp/prism-t-wind CARGO_PROFILE_DEV_DEBUG=0 \
  CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
  cargo test -p prism_world_residency --offline
CARGO_TARGET_DIR=/private/tmp/prism-t-wind CARGO_PROFILE_DEV_DEBUG=0 \
  CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
  cargo clippy -p prism_world_residency --offline --all-targets -- -D warnings
rustfmt --edition 2024 --check \
  pkg/prism_world_residency/src/scatter_wind.rs \
  pkg/prism_world_residency/text/unit/scatter_wind.rs
```

16 项风与交互测试覆盖：零风输出与基线逐位一致（含 `i64::MIN/MAX` 位置与 `u64::MAX` 时间）、采样与姿态确定性重放、实例切片顺序无关、重复实例键拒绝、倾斜与弯曲夹紧（含合并层的 clamp 路径被实际触达）、交互局部性与远端实例零扰动、交互集合规范化与重复 id 拒绝、清除交互后逐位恢复基线、生成预算三类 fail-closed、交互 work 预算在写入前拒绝、湍流噪声中心化统计、阵风周期性、地面/高度斜坡、胶囊径向 falloff、参数校验、质量与柔度单调性。

## 本机实测

2026-12-30，Apple M2/macOS、rustc 1.96.1，本机 dev profile（`debug = 0`）。`prism_world_residency` 库测试 135 项通过（新增 16 项，其余 119 项为既有回归，0 失败/忽略），`tests/scatter_brush_index.rs` 16 项通过，文档测试 1 项通过；`--all-targets` 严格 Clippy（`-D warnings`）与限定文件 `rustfmt --check` 通过。噪声中心化断言使用约 2 400 个样本的均值（解析风速 2 000 mm/s，容差 ±100 mm/s）与双向极值；未做频谱、相关长度或真实风洞对照。

本轮未运行 bench：新增路径是 CPU 逐实例循环，且本机磁盘仅剩约 13 GiB，禁止全 workspace 构建；下文不含墙钟或吞吐结论。

## 仍独立的边界

GPU 与生产渲染接线仍是 PLANNED：本切片的姿态没有进入顶点/实例缓冲、没有 skinning、没有 LOD 交叉淡化、没有产品 proxy renderer 路径，也没有画面质量或帧率结论。风场是作者可调的确定性近似，不是大气/CFD 模拟；阵风是单波长周期包络，湍流是单倍频 value noise，均未做多倍频叠加或能量谱校准。

姿态是逐实例的刚性倾斜加位移，不是骨骼或柔体解算，不处理自遮挡、互相穿插、地面穿模以外的碰撞或阴影更新。交互只支持球与胶囊的静态体积，没有时间衰减、连续扫掠（swept volume）、摩擦或堆叠传递；撤销只回到风场基线，不保留任意历史帧的交互栈。实例刚性参数（`height_mm`、`mass_g`、`compliance01`）由调用方提供，本层不从网格或材质推断，也不持久化。

`strength01` 与 `POSE_WORK_PER_INSTANCE` 一类的逻辑计量不是 CPU 时间或指令数承诺；预算不覆盖 Vec header、allocator 元数据/对齐、调用方持有的实例切片与交互集合载荷。crate 无 `tracing` 依赖（`Cargo.toml` 不在本切片写集），因此错误不自行记录，只返回结构化变体。
