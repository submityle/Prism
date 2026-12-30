# 散布风场姿态 → 放置实例记录（ABI v2）

## 状态

`prism_world_residency::pose_scatter_instances` 早就为每个散布实例派生风场姿态
（倾斜、弯曲、载荷），但这条数据此前没有任何 GPU 消费者：放置的实例记录里只有
xyz 与 f32 法线，屏幕上没有风。本模块是缺失的消费者——把姿态量化成 16 字节 side-band，
在 WGSL 里把倾斜施加到实例记录的法线上，使朝向真正进入可绘制的实例数据流。

已实现：ABI v2 定义（记录 116 字节不变 + 相邻 16 字节姿态）、整数定点量化与误差上界、
fail-closed 预算、复用 scratch 的批量打包、固定容量 GPU stage、device-free Naga 校验、
Apple M2/Metal 实卡回读验证。

未实现：弯曲位移上传（当前只在 flags 里报告）、把 stage 接进产品帧调度、向
`planet_placement_draw` 的管线注入（该消费端不在本次切片写集内）、逐实例风场时间累积
或风暴/笔刷交互的 GPU 侧重算。**这是破坏性 ABI 变更**：`words[28]` 从 reserved 0 变为
已施加倾斜毫度。

## 缺口与接法

记录格式由生产者 `planet_placement`（本次未改）定义，消费端 `planet_placement_draw`
以硬编码 stride `29`、`word(slot, field)` 读取，因此记录大小不能动。姿态只能作为
**相邻 side-band** 存在：每条记录配一条 `vec4<u32>`，由一个 compute kernel 把
`(base records, poses)` 重写成 `(v2 records)`，消费端继续按 116 字节 stride 读，
只是拿到的法线已经是风倾后的。side-band 与记录一一对应、调用方负责同长上传。

## ABI v2

记录（`SCATTER_WIND_PLACEMENT_RECORD_BYTES = 116`，`..._WORDS = 29`），v1 字节全部
保留原义，只有两处语义变化：

| word | v1 | v2 |
|------|----|----|
| 0..6 | identity（face/word/cell） | 不变 |
| 6..18 | xyz signed-i128 毫米，least-significant first | 不变 |
| 18..20 | f32 法线 | **风倾后的 f32 法线**（长度仍在 1 附近） |
| 21 | accepted/keep | 不变 |
| 22 | rank | 不变 |
| 23..27 | height numerator | 不变 |
| 27 | invalid | 不变 |
| 28 | reserved，恒 0 | **已施加倾斜的整数毫度**，`0` 表示未施加 |

姿态 side-band（`SCATTER_WIND_POSE_BYTES = 16`，一条 `vec4<u32>`）：

| word | 含义 |
|------|------|
| 0 | 倾斜轴 X，Q1.15，存 `i32` 位模式（`32767 == 1.0`） |
| 1 | 倾斜轴 Z，Q1.15，同上 |
| 2 | 倾斜幅度整数毫度（`0` = 静止，上限 `90000`） |
| 3 | 低 16 位 UNORM16 载荷，高 16 位 flags（bit0 BEND，bit1 STILL） |

`SCATTER_WIND_PLACEMENT_ABI_VERSION = 2`。静止姿态逐字节复现 v1 记录（含 `words[28] = 0`），
所以"没风"与"有风但没转"在字节层可区分：后者是退化几何（法线已与倾斜轴平行），
记录保持原法线且 `words[28] = 0`；`BEND` 表示姿态含本 ABI 不上传的弯曲位移。

## 量化与误差

姿态角度本来就是整数毫度，量化只发生在**方向**：单位 XZ 轴按 `round(tilt * 32767 / |tilt|)`
存 Q1.15，每分量半 LSB，因此方向误差 ≤ `0.5 * sqrt(2) / 32767 = 2.158e-5 rad = 1.236` 毫度。
幅度用整数平方根（floor），误差 ≤ 1 毫度；shader 侧 f32 `sin`/`cos`/`inverseSqrt` 另有
几个 ULP，远小于 `1e-3` 毫度。**总上界 1.5 毫度 = 2.62e-5 rad**，在 5 m 力臂上是
0.14 mm 尖端位移。角度为零时轴字段全 0（不存 NaN 归一化），`words[28] = 0`。

越界姿态（单分量 > 90000 或幅度 > 90000）直接报 `TiltOutOfRange` /
`TiltMagnitudeOutOfRange`，**不 clamp**：静默夹紧会改掉作者要求的轮廓。

## 确定性

打包路径只有整数与定点：`integer_sqrt`（逐位 Newton）与 `round_div_signed`（半个远离零），
没有 float、没有 hash map、没有全局状态、没有环境相关分支。每行只依赖自己那一行的姿态，
所以批次逆序后输出逐行镜像、重复打包位相同，与实例顺序和线程切分无关。GPU kernel 对同一
适配器可重放（回读测试两次位相同），但跨厂商 f32 `sin`/`cos` 不保证位相等，因此与 CPU
golden twin 的对照使用 `1e-5` 绝对容差而不是位比较。

## 预算（全部在分配/上传之前 fail-closed）

`ScatterWindPlacementBudget { max_instances, max_pose_bytes }`；scratch 先整体校验所有
`from_pose` 再 `admit_batch`，失败时暂存区与上一批都不动。`GpuScatterWindPlacement::new`
在创建资源前校验容量与 `max_buffer_bytes`（`16×capacity + 116×capacity + 16`）、
base records 缓冲是否至少 `116×capacity`；`upload_poses`/`encode`/`encode_records_readback`
逐次校验实例数与只读/可写绑定是否匹配，越界报 `ScratchTooSmall`/`ReadbackTooSmall`/
`InstanceCountExceedsCapacity`。0 实例不派发，也不多做一次 queue write。

## 内存与分配

每个实例固定放大 **16 字节** GPU side-band + **116 字节** v2 输出记录（若与 base 双缓冲
则 232 字节），外加一次性 16 字节 dispatch uniform；CPU 侧 scratch 为 16 字节/实例。
`encode` 不做任何 owned allocation/upload/submit/wait/readback，只按 `div_ceil(count, 64)`
派发 `@workgroup_size(64)`；scratch 复用后同一批次反复打包容量不增长。

## 验证

feature 组合 `gpu terrain_scatter`（`scatter_wind_placement` 只依赖 `gpu`；
`terrain_scatter` 用于同批运行既有行星/heightfield 路径）：

```
CARGO_TARGET_DIR=/private/tmp/prism-t-windgpu CARGO_PROFILE_DEV_DEBUG=0 \
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
cargo test -p prism_world_gpu --features "gpu terrain_scatter" --offline --no-fail-fast
```

2026-12-30 Apple M2 / macOS 27.0.1 / rustc 1.96.1 dev profile：库 186 项通过（本切片新增
11 项）、`scatter_wind_placement_gpu` 2 项通过，全包 313 项通过、0 忽略。既有
`tests/planet_placement.rs` 1 项失败与本切片无关——它把 `planet_placement.wgsl` 裸解析，
而生产代码在 `planet_placement.rs:318` 才把 `planet_placement_u256.wgsl` 前缀拼上，
该文件与其 shader 均未被本切片修改（`git status` 无变更），`I256` 未定义属 HEAD 既有问题。

device-free 半：`kernel_source_validates_without_a_device` 用
`wgpu::naga::front::wgsl::parse_str` + `Validator::new(ValidationFlags::all(), Capabilities::empty())`
校验 shader，无适配器也能在 CI 拦下 shader 语法/能力回归。

实卡半（`text/integration/scatter_wind_placement_gpu.rs`）：上传 6 条真实 116 字节记录，
跑一次 kernel 后回读并手工解码法线，适配器证据为
`backend: "Metal", device_type: "IntegratedGpu", device: "Apple M2"`（`is_hardware()` 断言，
软件适配器直接失败而非跳过）。实测读回：30° 倾斜 → `[0.49999997, 0.8660254, 0.0]`，
45° 倾斜 → `[0.7071067, 0.0, 0.70710677]`，退化几何（法线已与倾斜轴平行）→ `[1.0, 0.0, 0.0]`
且 `words[28] = 0`；静止姿态记录与输入逐字节相同；所有记录的 `[0..18]` 与 `[21..28]`
与输入完全一致；重复整批派发位相同。这是 readback 结论，不是 GPU timestamp 或产品帧时。

Clippy：`cargo clippy -p prism_world_gpu --all-targets --no-deps --features "gpu terrain_scatter" --offline`
下本切片文件 0 告警；crate 既有 7 项（`placement_render_bridge.rs:692/731/759` 的
`too_many_arguments`、`gpu.rs:154/164` 的 `result_large_err`、`planet_placement.rs:696`
的 `too_many_arguments`、`planet_placement.rs:834` 的 `useless_conversion`）如实列出，
不属本切片。`cargo fmt -p prism_world_gpu -- --check` 通过。

## 决策记录

- 不改 116 字节记录、不改既有 draw 管线绑定组：消费端硬编码 stride 29 且不在写集内，
  破坏 stride 会同时破坏未参与本次改动的绘制路径。代价是姿态要单独上传一条 side-band。
- 用"整数毫度角度 + Q1.15 轴"而不是四元数：residency 已是毫度，角度可零损失；只有方向
  需要量化，且误差可解析给出上界（四元数需要 4 次定点归一化，误差更难界）。
- 退化几何报 `applied = 0` 而不是静默旋转：消费端需要区分"没转"与"没风"，否则调试时
  无法看出是几何问题还是数据缺失。
- 弯曲位移本次只上报不上传：它是世界空间偏移，属于实例变换而不是朝向，需要与
  `scatter_wind_placement` 之外的放置变换合并，超出本切片写集。
- `push()` 单条入口保留：让没有 residency 输出的调用方（缓存姿态表、集成测试）也能
  走同一条打包路径，避免为测试绕过预算校验。
