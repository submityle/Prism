# 散布风场逐顶点变形 + LOD 交叉淡化（ABI v1）

## 状态

`scatter_wind_placement` 把风场施加到散布实例上，但它是**整实例刚体倾斜**：一个实例
的所有顶点转同一个角度。草叶、树苗、蕨类不是这样动的——根部固定，越往上弯得越多。
本模块是缺的那一层消费者：把每实例姿态变成**逐顶点弯曲**，并在同一顶点的两个 LOD
采样之间按权重交叉淡化，使散布物换细分档时不跳变。

已实现：ABI v1 定义（instance/vertex/record/params 四块，全整数）、`h²` 增长律的
整数弯曲旋转、Q16 权重交叉淡化与端点逐位精确、normals 同角度旋转并重归一、14 类
fail-closed 校验、纯主机账本（准入/字节记账/变更分类）与设备侧缓存（pipeline +
buffer + bind group）分离、device-free Naga 校验、Apple M2 / Metal 实卡回读验证。

未实现（边界）：不接产品帧、不改 `prism_render_*`、不与 `planet_placement_draw`
共享管线；不做风场时间累积/风暴重算（仍只消费
`prism_world_residency::scatter_wind` 已算好的 `ScatterWindPose`）；不做 GPU 侧
LOD 选择（淡化权重由调用方给）；`prism_world_residency` 一行未改。

## ABI v1

四块全小端 u32、全整数，`SCATTER_WIND_DEFORM_ABI_VERSION = 1`。

| 块 | 字数 | 字节 | binding | 角色 |
|----|------|------|---------|------|
| instance | 6 | 24 | 1, read | 每实例一条 |
| vertex | 6 | 24 | 2 和 3, read | 每 (实例, 顶点) 每 LOD 一条 |
| record | 8 | 32 | 4, read_write | 每 (实例, 顶点) 一条 |
| params | 8 | 32 | 0, uniform | 每次 dispatch 一条 |

instance 字段：`height_mm`（1..=32767）、`dir_x_q15`、`dir_z_q15`（Q15，i32 位模式）、
`bend_mm`（`h == 1` 处位移，0..=32767）、`strength_and_flags`（低 16 位 `strength01`，
高 16 位 flags）、`reserved`（必须 0）。

vertex 字段：`x_mm`、`y_mm`、`z_mm`（枢轴局部毫米，球半径 ≤ 32000）+ `nx_q15`、
`ny_q15`、`nz_q15`（法线，长度 32767）。

record 字段：`x_mm`、`y_mm`、`z_mm`、`weight_q16`、`nx_q15`、`ny_q15`、`nz_q15`、
`flags`。params 字段：`count`、`vertices_per_instance`、`weight_q16`、
`instance_count`、`abi_version`、`flags`、`reserved0`、`reserved1`。

flags：instance `STILL = 1`；params `LOD_B_PRESENT = 1`；record
`PROCESSED = 1`、`BENDED = 2`、`STILL_INSTANCE = 4`、`LOD_B_USED = 8`。

常量：`WORKGROUP = 64`、`ENTRY = "scatter_wind_deform_main"`、`Q15_ONE = 32768`、
`Q15_MAX = 32767`、`MAX_HEIGHT_MM = 32767`、`MAX_BEND_MM = 32767`、
`MAX_VERTEX_RADIUS_MM = 32000`、`MAX_VERTICES_PER_INSTANCE = 4096`、
`WEIGHT_ONE = 65536`、`DIRECTION_TOLERANCE_Q15 = 8`、
`CPU_GPU_DISPLACEMENT_BOUND_MM = 0`、`BLEND_MIDPOINT_BOUND = 1`。

## 弯曲的数学定义

枢轴在局部 `y == 0`，顶在 `y == height`：

```text
t        = clamp(y, 0, height)
b(t)     = bend * t * t / height / height            h^2 增长律（整数：先除 height 再乘）
D        = ceil_isqrt(height^2 + b(t)^2)             向上取整，见下
cos, sin = (height << 15) / D, (b(t) << 15) / D      Q15，32768 == 1
```

顶点绕「垂直于风向的水平轴」按该角度旋转：

```text
along  = (d.x * x + d.z * z) >> 15
across = (d.z * x - d.x * z) >> 15
along' = (along * cos + y * sin) >> 15
y'     = (y * cos - along * sin) >> 15
x', z' = d * along' + perp(d) * across 的分量展开
```

`y` 进旋转不 clamp，只有角度用 clamp 过的 `t`：枢轴下方/枢轴上的顶点 `sin == 0`，
**整块逐位复制输入**（这是 rest pose 与枢轴环逐位固定的机制，不是近似）；顶面之上
继续用顶端角度，所以变形沿整个高度连续。法线用同一 `cos`/`sin` 旋转后按
`c * 32767 / length` 重归一到 32767，保证 record 仍是合法的下游 ABI 顶点。

**斜边为什么必须向上取整。** 最初的实现用 `floor(isqrt(·))`。当 `height = 1,
bend = 1` 时 `D = 1`，而真实斜边是 `√2`，于是 `cos = sin = 32768`，这个「旋转」的
范数是 `1.414 × Q15_ONE`：它不是旋转而是放缩。一个 `y = 32000` 的顶点被送到半径
45254，超出 ABI 球面 32767，并让后面的 record 混合（`|a| ≤ 32767` 的乘法）越界。
向上取整后 `D ≥ |(height, b(t))|`，`(cos, sin)` 范数 `≤ 32768`，映射变成**收缩的**，
`|p'| ≤ |p| ≤ 32000 < 32767` 对任意合法输入都成立。这一条由单测
`deformation_stays_inside_the_abi_sphere` 覆盖（3 方向 × 4 高度 × 3 弯曲 × 6 顶点样本，
其中包含比实例还高的顶点）。

取整带来的精度代价是 1 mm 量级，且方向**变好**：`height = 1000, bend = 200` 的顶端
（真实 atan(0.2) = 196.1 / 980.58 mm）由 `(196, 981)` 变为 `(195, 980)`。

## LOD 交叉淡化

两档 LOD 各自独立弯曲，再按 Q16 权重逐分量混合：

```text
mix(a, b, w) = ((a * (65536 - w) + 32768) >> 16) + ((b * w + 32768) >> 16)
```

端点**逐位精确**：`w == 0` 时第二项是 `32768 >> 16 == 0`，第一项是 `a`（被丢弃的
`+32768` 严格小于移位量 2^16，不产生进位）；`w == 65536` 对称。所以 `w = 0/1` 的
record 与单档 record 逐位相同——这就是「换档不跳变」的准确含义。区间内每分量与精确
有理混合的偏差 `≤ BLEND_MIDPOINT_BOUND = 1`，因为两项各自独立取整，误差不抵消也不放大。

## 预算与 fail-closed

`ScatterWindDeformBudget` 限定驻留实例数、单条目的顶点数、驻留顶点数、驻留字节、
驻留工作量（每次 dispatch 每顶点 1 单位）。全部用 checked 算术在
`ScatterWindDeformLedger::plan` 里检查——**先于**分配、先于首写、先于记账提交；
被拒请求不动驻留集、不动计数器、不推进 `generation`。`plan`（纯函数）与 `commit`
（重校验）两段式让设备侧可以在中间做分配，分配失败就不会留下「有账无物」的条目。

ABI 对内容同样 fail-closed：越界 height/bend/direction/顶点半径/法线长度/权重、
非零 reserved、外来 ABI 版本、顶点数与形状不匹配，全部**具名报错**而不是静默 clamp。
clamp 会把 bug 变成看起来正常的画面，这与本 crate 的 fail-closed 原则冲突。

错误类型是独立的 `ScatterWindDeformError`（20 个变体），不扩任何既有枚举。

## 两层结构

- 主机账本 `ScatterWindDeformLedger`（无 adapter 即可测）：`plan`/`commit`/`insert`/
  `remove`/`clear`/`resident`/`keys`（排序）/`generation`/字节与工作量计数。键是
  `(ScatterCandidateKey, lod_pair)`——LOD 档对是值而不是键的一部分会让「同一条目换
  权重」变成新增；这里把档对放回键里，权重仍是值，所以换权重只改一个 params 字。
- 变更分类 `ScatterWindDeformChange{Inserted, Unchanged, Rebuilt(Reason)}`，
  `Reason{ShapeChanged, WeightChanged, GeometryChanged}`，声明顺序即比较顺序
  （shape 最重，必须压过 weight：缓冲按顶点数分配）。`Unchanged` 不写、不分配、
  不推进 generation；`Rebuilt(WeightChanged)` 只写 params，不动几何。
- 设备侧 `GpuScatterWindDeform`：一个 compute pipeline、一套 bind group layout、每
  条目 5 个 buffer + 1 个 bind group。`new` 先对
  `min(max_storage_buffer_binding_size, max_buffer_size)` 做 `DeviceLimit` fail-closed。
- `encode_readback` **先 encode dispatch 再 copy**：`terrain_lod_morph_residency` 曾
  出现「只 copy 不 dispatch」读回全 0 的假通过，本模块用两道保险——顺序保证，以及
  record 的 `PROCESSED` 位（测试逐条断言，只 copy 会读到 0 而失败）。

## 验证证据

`CARGO_TARGET_DIR=/private/tmp/prism-t-winddeform CARGO_PROFILE_DEV_DEBUG=0
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 cargo test -p prism_world_gpu
--features "gpu terrain_scatter planet_terrain_rhi" --offline`

- lib **248 passed, 0 failed**（基线 230 + 本模块 18），
  26 个集成 target 全绿（158 项）+ doc-tests，共 0 failed。
- `scatter_wind_deform_gpu`：**5 passed**，Apple M2 / Metal / IntegratedGpu 上真实
  执行（非跳过，`--nocapture` 打印 `AdapterEvidence { backend: "Metal", device:
  "Apple M2" }`）。
- CPU/GPU 一致性：6 条 record × 6 个几何字，位移分量最大差 **0 mm**
  （`CPU_GPU_DISPLACEMENT_BOUND_MM = 0`），即逐位相同；顶端读回 `(195, 980, 0)`，
  与手推的整数序列一致，也与 atan 闭式（196.1 / 980.58）差 ≤ 1 mm。
- 端点：`w = 0` 与 `w = 65536` 的 record 与 CPU 单档结果逐位相同（且两档都报告
  `LOD_B_USED`，说明是混合退化而不是丢档）。
- 静止实例：record 的 position/normal 与输入 vertex 逐字相同，`BENDED` 位为 0，
  `STILL_INSTANCE` 位为 1；对照组（倾斜实例顶端）确实移动，断言非空。
- 确定性：同一 storage 连续两次 dispatch 的 32 B record 逐字节相同。
- fail-closed：`max_instances` 差一即拒且 `entry_count() == 0`、`records()` 为
  `None`（拒绝发生在分配前）；未知 key 读回是 `UnknownKey`；目标小于 record 块是
  `ReadbackTooSmall { required: 192, available: 16 }`。
- 单测另覆盖：ABI 尺寸冻结、instance/vertex 往返（含对角线与静止）、`h = 0` 逐位
  恒等、`h = 1` 位移落在整数几何上、混合中点 ≤ 1、5 条预算各差一 fail-closed、
  reserved/version/height/bend/direction/normal 越界具名拒绝、两次打包逐位相同、
  账本变更分类与 `commit` 重校验、naga 校验 WGSL（entry 名/workgroup `[64,1,1]`/
  4 个 storage 数组 stride 与常量一致）。

## 决策点

1. **整数而非浮点**：CPU 参考与 WGSL 必须是同一棵表达式树。`clippy.toml` 还禁止
   CPU 侧直接调 `f32::sin` 等方法，整数路径同时满足确定性与 lint 约束。
2. **斜边向上取整**（而非 clamp `cos`/`sin`）：取整让映射整体收缩，边界对所有输入
   成立；clamp 只能修个别点，且会引入不连续的姿态。
3. **`sin == 0` 短路复制**：让 rest pose 与枢轴环逐位固定，否则「近似不动」会在多次
   叠加后漂移。
4. **权重留在值里、档对放进键**：换权重复用几何（只写 params），换档对才是新条目。
5. **错误枚举独立**：`ScatterWindDeformError` 不改既有枚举，避免把新失败模式混进旧
   语义。
6. **读回先 dispatch 后 copy + `PROCESSED` 位**：曾有过只 copy 的假通过，两道保险
   让这类回归变成失败而不是通过。
