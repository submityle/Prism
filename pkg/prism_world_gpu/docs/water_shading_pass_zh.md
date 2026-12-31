# water_shading_pass：把着色属性接进可执行渲染图

本文记录 `pkg/prism_world_gpu/src/water_shading_pass.rs` 的设计取舍。它是
`water_shading`（属性内核）与 `water_render_graph`（几何声明层）之间缺失的那一环：
上一片结束时，`WaterShadingRecord` 已经被实卡逐字节验证，但**没有任何 pass 读它**，
所以菲涅尔和法线对画面零影响。本切片补上消费端，让属性真的改变像素。

## 1. 位置与接口

```rust
pub fn plan_water_shading_frame(
    source: &WaterShadingSource<'_>,
    frame: &WaterShadingPassFrame,
    budget: &WaterShadingPassBudget,
) -> Result<WaterShadingPassPlan, WaterShadingPassError>;

pub fn build_water_shading_render_graph(
    extent: Extent3d,
    targets: WaterShadingPassTargets,
    stage: WaterShadingPassStage,
    frame: WaterShadingPassFrame,
    source: WaterShadingSource<'_>,
    budget: &WaterShadingPassBudget,
) -> Result<RenderGraph, WaterShadingPassError>;
```

`plan_*` 与 `build_*` 共用一次内部 `plan_frame`，所以「先算计划再建图」与「直接建图」
不可能对同一帧给出不同的记录数/顶点数/draw 数。`WaterShadingSource` 里同时有
`&WaterShadingField`（主机侧真值）与四个导入缓冲描述：图必须知道设备缓冲的真实字节
数才能做容量断言，同时也允许调用方复用已上传的缓冲。

## 2. 命令流及其恒定性

| 序号 | 命令 | 依赖什么 |
| --- | --- | --- |
| 0 | `SetPipeline(stage.pipeline)` | 常量 |
| 1 | `SetBindGroup(0, stage.bind_group)` | 常量 |
| 2 | `SetVertexBuffer(0, vertices, 0, size)` | 顶点缓冲字节数 |
| 3 | `SetIndexBuffer(Uint32, indices, 0, size)` | 索引缓冲字节数 |
| 4..4+N | `DrawIndexed(first..end, 0, 0..1)` | 每条 strip 一条 |

`WATER_SHADING_PASS_BIND_COMMANDS = 4`，总命令数 `4 + N`，由
`water_shading_pass_command_count(draws)` 给出同一条闭式（`saturating_add`）。
不变量：**没有任何一条命令由记录数、着色值、菲涅尔或法线决定**。换一批属性值、
换一个视向，命令流逐条相同 —— `text/unit/water_shading_pass.rs` 里
`the_command_stream_does_not_depend_on_the_shading_values` 就是这条性质的守卫。

不做 `MultiDrawIndirect`：strip 是 ABI 的绘制单位，合批要么假设「strip 在索引缓冲里
首尾相接」（生产者的实现细节，不是契约），要么另造一份间接记录。水面条带的数量级
（湿 reach 数 + pond 数）远小于地形那种逐 tile 绑定，收益不足以换取一个假的通用性。

## 3. 颜色与深度必须 `Load`

```rust
builder.color_attachment_load(color, LoadOp::Load)?;
builder.depth_attachment_load(depth, DepthLoadOp::Load)?;
```

水面是**叠加层**。`builder.color_attachment()` 走 SSA 默认装载策略（`Clear`），会把
前序地形/天空 pass 的输出整块刷掉 —— 这是本项目踩过的真回归，不是理论风险；深度
`Clear` 同理会把地形从深度平面抹掉，之后任何地形 pass 都会被水面盖住。实卡测试用
「前置 pass 先把颜色清成哨兵红 `[255,0,0,255]`、深度清 1.0」证明这两个 `Load` 真的
生效：水面画过的地方变蓝、干槽和未覆盖区域保持红色。

调用方 pipeline 合同（图只给合同，设备侧不校验）：`depth_compare = LessEqual`、
`depth_write_enabled = false`、`cull_mode = None`。

## 4. 着色模型

全整数 Q16.16，主机孪生 `text/reference/water_shading_pass.rs` 逐位复现：

```text
cosine = clamp(n · UP, 0, 65536)
light  = ambient + mul_q16(diffuse, cosine)
mixed  = base + mul_q16(sky - base, fresnel)
shade  = clamp(mul_q16(mixed, light), 0, 65536)
byte   = (shade * 255 + 32768) >> 16
```

`mul_q16(x, y) = (x * y) >> 16` 不能直接乘：文档调色板下 `(sky - base) * fresnel`
可达 `65536 × 65536 = 2³²`，比 `i32` 多一位，32 位回绕会把水面染成没人作者过的颜色。
拆成高低半之后

```text
mul_q16(x, y) = (x >> 16) * y + (((x & 0xFFFF) * y) >> 16)
```

是**精确**的（`x · y = high · y · 2¹⁶ + low · y`，`low · y ≥ 0` 故 `>> 16` 即下取整），
且 `low · y` 落在 `u32` 内，因为第二操作数恒为 `[0, 65536]` 的 Q16.16 分数：
`fresnel` 来自记录、`cosine` 被钳过、`light ≤ ambient + diffuse ≤ 65536`（后者由样式
校验保证）、`mixed` 是两个颜色的凸组合。

`light` 用的是常量方向光 `LIGHT_Q16 = [0, 65536, 0]`（Q16.16 的上方向），
`dot_q16` 因此要求光照分量非负。这一层故意简单：本切片的验收标准是「属性真的调制
像素且设备与孪生逐位一致」，不是做一套水文光照。

## 5. 字节布局

uniform 128 B（little endian，四字节车道）：

| offset | 字段 | 含义 |
| --- | --- | --- |
| 0 | `view_projection` | 4 × `vec4<f32>`，**行主序**，车道 `i` 是第 `i` 行 |
| 64 | `base_color_q16` | 基色 rgb，`w` = 环境项 |
| 80 | `sky_color_q16` | 天空色 rgb，`w` = 漫反射项 |
| 96 | `grid` | `x`/`y` = 格栅原点，`z` = 宽，`w` = 高 |
| 112 | `cell_meta` | `x` = `cell_mm`，`y` = 记录数，`z` = ABI 版本，`w` = 保留 |

行主序 + 显式点积是刻意的：列主序会让 uniform 成为 Rust 镜像的转置，正是这种静默
误读最容易在设备上才暴露。`meta` 单独是 WGSL 保留关键字，故字段名是 `cell_meta`；
**偏移而不是名字**才是契约。

记录 ABI 未动（上一片的对外契约）：32 B / 8 字，字 0..2 = 法线 Q16.16，
字 3 = 视线余弦，字 4 = 菲涅尔 Q16.16，字 5 = 边掩码，字 6 = 保留，字 7 = ABI。

格栅缓冲每 slot 一个 `u32`：`0` = 干槽，否则「记录下标 + 1」（偏置让 0 有意义）。
片元用**插值后的世界坐标**反查 slot，落在格栅外或干槽就 `discard` —— 于是干槽保留
前序 pass 的颜色，而不是被涂成水面色。

## 6. 预算与 fail-closed

`WaterShadingPassBudget { max_records, max_vertices, max_bytes, max_draws }`，
DEFAULT `{1<<20, 1<<22, 256 MiB, 4096}`：

- 记录数 = 湿地格数；
- 顶点数 = `mesh.vertices().len()`；
- 字节 = `records × 32 + vertices × 16 + indices × 4 + slots × 4 + 128`；
- draw 数 = `strips.len()`。

四维都在**首次 `try_import_*` 之前**检查，差一即拒（不截断），上限为 0 直接报
`DegenerateBudget` —— 零上限是配置错误，不是「什么都不画」。这一层同时挡住两种失败：
容量不足在录制时就是设备错误，而预算不足是应该在帧开始之前就知道的事。

8 级校验顺序：extent → 两个 target → 纹理别名 → 预算定义 → 空输入 → `plan_frame`
→ 导入 → 声明 pass。其中 target 校验里有一条渲染图看不见的规则：**颜色目标不得是
depth-stencil 格式、深度目标必须是**。`TextureDesc` 对渲染图是不透明的，漏了这条只会在
录制到一半时以 pipeline 创建失败爆出来。

## 7. 空输入

零记录或零 strip → `RenderGraph::new(extent)`：0 pass、0 绑定、0 命令。不 panic、
不绑空缓冲（`nonzero` 在任何 `try_import_buffer` 之前就把 0 字节挡成 `EmptyBuffer`）。
实卡测试先发一帧满的、再发一帧空的，断言第二轮 0 pass 且颜色平面逐像素等于第一轮。

## 8. 八维评估（CODE_RULES §12）

| 维度 | 判断 |
| --- | --- |
| 性能 | 帧级绑定 4 条 + 每 strip 一条 draw；无逐格 draw，无 indirect 记录，无重分配 |
| 效果 | 实卡 5 格 → 5 色；同一格换视向 `[22,64,91] → [109,163,190]`；干槽不改色 |
| 易用性 | 一个 `build_*` + 一个 `plan_*`；样式有 `DEFAULT`，预算有 `unlimited` |
| 易维护性 | 公式只有 5 步，三处实现（Rust / 孪生 / WGSL）互为规格 |
| 易拓展性 | 新光照/新调色板是 uniform 车道与样式结构体，不动命令流 |
| 易迭代性 | `plan_*` 闭式让容量/预算可在录制前判定，改参数不需要跑设备 |
| 健壮性 | 四维预算 + 8 级校验 + 五类 strip 分区检查，全部 fail-closed |
| 安全 | 全整数定点、无原子、存储绑定只读、无 `unsafe`、`src/` 零 `unwrap/expect/panic!` |

**权衡记录（§12.1）**：

1. *每 strip 一条 draw vs `MultiDrawIndirect`*：选前者。间接记录要么假定索引缓冲里
   strip 首尾相接（生产者的实现细节），要么另造 20 B 记录；水面条带量级小，换不到收益。
   代价是 draw 数随条带数线性增长，由 `max_draws` 兜底。
2. *整数 Q16.16 vs `f32`*：选整数。设备与孪生必须逐位一致，`f32` 会因驱动是否把
   `a*b+c` 收成 FMA 而分叉；整数还顺带让误差可枚举。代价是只有 16 位小数精度，
   够菲涅尔不够高光（见 §10）。
3. *常量样式 vs 逐帧美术参数*：先选常量样式（`WaterShadingPassStyle::DEFAULT`），
   因为它让「设备 == 孪生」这条验收不受资产影响。代价是调色板暂时不可运行时调整。
4. *格栅缓冲放主机侧生成*：选主机侧，因为记录下标的偏置规则必须与记录缓冲同源。
   代价是设备端生成记录时需要重排下标（见 §10）。
5. *干槽 `discard` vs 涂成基色*：选 `discard`。水体只覆盖湿地格，把干槽涂色会让
   格栅包围盒变成一块矩形水面，这是比「少画一点」严重得多的错误。

## 9. 验证

- `text/unit/water_shading_pass.rs`（15 项，null driver）：命令流 `4 + N`、换着色值
  命令流不变、颜色与深度 `Load`、空帧 0 pass、五个缓冲角色各导入一次且只绑一次、
  uniform 车道布局、格栅偏置与干槽、plan 闭式、四维预算「−1 拒 / 恰好准入」、
  零预算、记录缓冲对齐与长度、别名、样式域、`cell_mm` 域、extent/target。
- `text/integration/wgsl_compile.rs`（+1 项，免设备）：解析 + 校验、恰好 2 个入口、
  3 个绑定（0 Uniform、1/2 Storage LOAD）、只允许 f32 宽度、非注释行不含 `atomic`。
- `text/integration/water_shading_pass_gpu.rs`（3 项，实卡 Apple M2 / Metal）：
  属性调制 + 孪生逐位一致、斜视向改菲涅尔、空帧不改前序结果。
- 回归：`passed = 686, failed = 0`（基线 667，+19），`cargo fmt --check` 退出 0。

## 10. 未完成边界

- 单方向光：`LIGHT_Q16` 是编译期常量，没有逐帧太阳方向/强度。
- 调色板是常量样式，不是美术资产，也不做时间/深度相关的吸收。
- 水面之间无透明排序与自遮挡：叠加层不写深度，多层水体需 OIT 或深度预通道。
- 无 CPU fallback（与 `water_shading` 同样的边界）。
- 一帧一个 pass：无 chunk、无视锥剔除、无 LOD。
- 格栅缓冲在主机侧生成；设备端生成记录需要下标重排。
- 法线精度 2.3 ulp 只够菲涅尔，高光（需要至少 10 位有效）不够。
- 未接 `prism_render_app`（按分工由主会话接线）。

## 11. 本切片发现的缺陷

1. `meta` 是 WGSL 保留关键字 —— 直接 `create_shader_module` 失败。先补 `wgsl_compile`
   门禁再修，门禁在无设备下复现了这条错误。
2. 朴素 `(sky - base) * fresnel` 等乘积在 `i32` 下溢出（可达 `2³²`），先由孪生的
   `attempt to multiply with overflow` 抓到，再由设备证实；改高低半拆分后两边逐位一致。
3. 孪生把 `cell_mm` 当 `f32` 位模式解码（`f32::from_bits(1000)` 是次正规数），
   世界坐标除以它直接落到格栅外。
4. `validate_target` 不区分颜色/深度格式，深度格式当颜色目标能通过全部静态断言。
