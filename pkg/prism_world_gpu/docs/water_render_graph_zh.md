# 水面几何 → render graph 接缝（`water_render_graph`）

把 `water_surface` 已生成并已在实卡上验证过的水面几何（焊接顶点 / strip / 每格记录）
变成一条**可执行的渲染图**：一个 raster pass、`2 + N` 长度的恒定命令流、颜色与深度
都是 `Load` 的叠加语义、四维预算在建图之前 fail-closed。

## 1. 状态与范围

**状态：SHIPPED。** 生产代码 `src/water_render_graph.rs`（无 feature 门控）；null driver
10 项（`text/unit/water_render_graph.rs`）；实卡读回 2 项（`text/integration/water_render_graph_gpu.rs`，
`required-features = ["gpu"]`）。Apple M2 / Metal 实机通过，判据见 §7。

在此之前水面几何是**算出来就丢**的：`WaterSurfaceMesh` 有顶点、strip、记录，但没有任何
pass 消费它。本模块补上的正是这一段 —— 「几何可用」到「帧里真的画出来」之间的接缝。

契约边界：

- 本模块**不**建 pipeline、**不**建 buffer、**不**持设备，只产出 `RenderGraph`。上传、
  驻留、提交是调用方的职责（与 `planet_terrain_render_graph` 同一条分层）。
- 输入是 `&WaterSurfaceMesh` **加上**顶点/索引缓冲的导入描述，而不是 mesh 自己序列化：
  图必须知道设备缓冲的**真实字节数**才能做预算与尺寸断言；同时必须允许调用方复用已经
  上传好的缓冲（`vertices_bytes()`/`indices_bytes()` 是带分配的序列化，一帧一次不该发生）。
- pipeline 的状态（`depth_compare`、`depth_write_enabled`、`cull_mode`）由调用方在建
  pipeline 时决定，图只能在文档里给合同（§4），不能强制。这是刻意的：图不认识 shader，
  假装能校验它只会让错误更晚、更难定位。

```rust
pub fn build_water_surface_render_graph(
    extent: Extent3d,
    targets: WaterSurfaceTargets,
    stage: WaterSurfaceDrawStage,
    frame: WaterSurfaceFrame,
    surface: WaterSurfaceGeometry<'_>,
    limits: WaterSurfaceGraphLimits,
) -> Result<RenderGraph, WaterSurfaceGraphError>;
```

`WaterSurfaceGeometry<'a> { mesh: &'a WaterSurfaceMesh, vertices: WaterSurfaceImportedBuffer, indices: WaterSurfaceImportedBuffer }`
—— `WaterSurfaceFrame` 是两块 uniform（`view_projection` 64 B、`params` 32 B），
`WaterSurfaceDrawStage` 是 `{pipeline, bind_group}`。

## 2. 命令流模型

**每条 strip 一条 `draw_indexed`，一条 strip 装 base vertex 0。** 命令流长度是闭式的：

```text
commands = WATER_SURFACE_GRAPH_BIND_COMMANDS + strips = 4 + N
  [0] SetPipeline(stage.pipeline)
  [1] SetBindGroup(0, stage.bind_group, [])
  [2] SetVertexBuffer(0, vertices, 0, len·16)
  [3] SetIndexBuffer(indices, Uint32, 0, len·4)
  [4 + i] DrawIndexed(strip[i].first_index .. strip[i].end_index(), 0, 0..1)
```

`water_surface_command_count(draws)` 就是这条式子（`saturating_add`，没有隐藏分支）。

为什么是「每 strip 一条」而不是合并成一条：

- **strip 已经是 ABI 的绘制单位。** `WaterSurfaceStrip{first_index, index_count, reach, kind}`
  的唯一用途就是描述一次绘制；`kind` 区分 reach 与 pond，`reach` 指向声明下标。合并成
  一条要么假设「所有 strip 在索引缓冲里首尾相接」（今天恰好成立，但那是生产者的实现细节，
  不是契约），要么另建一份 20 B 的间接记录 —— 后者等于在主机侧再造一种记录格式，与本
  模块「只做声明」的定位冲突。
- **N 很小。** 条带数 = 湿 reach 数 + (有 pond 记 1)。512 条 reach 的一帧是 516 条命令，
  与地形那种「每 tile 两条绑定」的量级不同；把它换成 `MultiDrawIndirect` 需要额外的
  `INDIRECT_FIRST_INSTANCE` 能力门禁与计划缓冲，收益与复杂度不成比例。
- **绑定是帧不变量。** 焊接后全部顶点在一个缓冲里，全部索引在一个缓冲里，所以
  `SetVertexBuffer`/`SetIndexBuffer` 各只有一次，N 条 draw 共用。合批能省的只有 draw
  调用本身，而这正是 strip 语义要保留的东西。

> 与 `docs/water_surface_geometry_zh.md` §4.4 的差异：该节写「每个湿地 cell 一条 strip」，
> 与代码不符。`WaterSurfaceMesh::build` 里 `strips.push` 只有两处：每条 reach 一次、
> **所有 pond 合计一次**（`reach = WATER_SURFACE_STRIP_NO_REACH`）。以代码为准；
> 实卡测试的一帧（2 reach × 2 cell + 0 pond）实测 `strips = 2`、`vertices = 9`、
> `indices = 24`，与「每 cell 一条」（应为 4 条）不同。

空水面 = **0 pass 的合法空图**（`RenderGraph::new(extent)`），不是错误：一个水下没有水的
帧是正常的帧。零长顶点/索引缓冲在空水面下被接受（没有 draw 会读它），非空水面下则是
`EmptyBuffer`（§5）。

## 3. 颜色：`Load` 而不是 `Clear`（有断言）

水面是**叠加层**：前序 pass 已经把地形、天空、远景画进了同一张颜色目标。这里若 `Clear`，
它上面的所有东西都会被抹黑。所以：

```rust
builder.color_attachment_load(color, LoadOp::Load);
```

并有两道断言守着：

1. null driver：`descriptor.color_attachments[0].load == LoadOp::Load`，且 `store == StoreOp::Store`
   （测试 `water_composes_without_clearing_colour_or_depth`）。这条断言是必要的 ——
   `PassBuilder` 的 `color_attachment()` 走 SSA 默认装载策略（`Clear`），用它合成会把前序
   结果刷掉，而**图仍然能编译、仍然"看起来对"**。
2. 实卡：pre-pass 把颜色目标清成**红**，水面 pass 之后再读回。若把 `Load` 写成 `Clear`，
   水面矩形之外不再是红 —— 见 §7 的四角判据。

`StoreOp::Store` 两边都钉住，避免「画了但没写回」这类静默丢帧。

## 4. 深度：`Load` + 由调用方 pipeline 决定 test/write

图只做一件事：`depth_attachment_load(depth, DepthLoadOp::Load)`。

**为什么 `Load`**：水下地形在更早的 pass 里已经写过深度。`Clear` 会把地形从深度平面上
抹掉，随后若地形在水面之后才画（或画在水面之后的任何 pass），水面就会盖住本该在前面的
地形。深度平面与颜色平面同属「帧的既有状态」，水面只在其上做决策。

**pipeline 合同（调用方必须满足）**：

| 状态 | 取值 | 理由 |
| --- | --- | --- |
| `depth_compare` | `LessEqual` | 水面与水下地形常常同深（水面贴着地形顶点高度），`Less` 会把这类像素判为失败并留下空洞 |
| `depth_write_enabled` | `false` | 水面是薄层叠加物：写深度会让后画的下一层水域 / 水面上的特效被自己遮掉，也会让同一帧内两条重叠水面互相剔除 |
| `cull_mode` | `None` | 水面四边形朝向取决于 lattice 角点顺序与相机，剔除会随视角吃掉一半水面 |

**代价（如实写）**：不写深度 ⇒ 水面之间不自遮挡。今天的水面是单层地表水（一个格子只有
一个水位、一个高度），所以没有可以自遮挡的东西；真正需要多层透明水体时应当走深度预通道
或 OIT，那不在本图范围内（§8）。另外 `LessEqual` 在深度预乘/反向 Z 的管线里需要跟着
换，图不校验这一点 —— 只校验附件语义（§5 的 `InvalidTarget`）。

## 5. 预算 fail-closed（四维，全部在建图之前）

```rust
pub struct WaterSurfaceGraphLimits {
    pub max_draws: u64,          // DEFAULT 4096
    pub max_unique_buffers: u64, // DEFAULT 4
    pub max_vertex_bytes: u64,   // DEFAULT 256 MiB
    pub max_strip_bytes: u64,    // DEFAULT 1 MiB
}
```

四维各自计价的口径：

| 维度 | 计价 | 为什么单独一维 |
| --- | --- | --- |
| draw 数 | `strips.len()` | 直接是命令流长度，是 CPU 侧提交成本与 GPU 侧 draw call 成本 |
| 唯一缓冲 | 4（顶点、索引、两块 uniform） | imported buffer 去重后的真实绑定数；别名会让它变小，为别名而超限的帧应当被拒 |
| 顶点字节 | `vertices.len() · 16` | 顶点缓冲的 ABI 口径，与 `WATER_SURFACE_VERTEX_BYTES` 同一常量 |
| strip 字节 | `strips.len() · 16` | 本图**不绑定** strip 缓冲（strip 在声明期被消费成 draw 命令），这一维计价的是「这一帧依赖多少条 strip 记录」。它挡住的是「顶点很少但条带爆炸」的帧（例如大量碎片化 pond），那类帧的 CPU 侧成本与顶点无关 |

语义是**差一即拒，不截断**：预算准入是整帧的，不存在「画一部分」。四维各取
「准入值 − 1」都有测试（`each_budget_dimension_rejects_one_unit_over`），取 0 则报
`Degenerate*Budget` —— 0 不是「什么都不画」，而是一个永远画不出东西的配置，应当显式失败
而不是在运行时静默产空帧。

检查全部发生在**第一次 `try_import_*` 之前**：拒绝路径上 `RenderGraph` 一个字节都没被
改过（`plan_frame` 是纯函数，只吃 `&WaterSurfaceMesh` 与 limits）。

## 6. 校验顺序（全部在改图之前）

`build_water_surface_render_graph` 的顺序是固定的，每一级都不依赖下一级：

1. `validate_extent`：宽/高非零、`depth_or_array_layers == 1`
2. `validate_target`（颜色、深度各一次）：`D2`、`mip_level_count > 0`、usage 含
   `RENDER_ATTACHMENT`、`array_layers == 1`、导入的 `mip_levels > 0`
3. `AliasedTexture`：颜色与深度不得是同一张纹理
4. `validate_limits`：四个 `Degenerate*Budget`
5. 空 strips → 直接返回 `RenderGraph::new(extent)`（0 pass）
6. `plan_frame`：空缓冲 / 对齐（顶点 16 B、索引 4 B）/ 容量（`BufferSizeMismatch`）/
   strip 分区（kind、非空、界内、连续、全覆盖）/ 缓冲别名 / 四维预算
7. 导入 2 纹理 + 4 buffer（按 `BufferId` 去重）
8. 声明唯一 pass

`WaterSurfaceGraphError` 共 22 个变体。其中 **5 个当前不可达**：
`StripKindOutOfRange`、`EmptyIndexRange`、`StripOutOfBounds`、`StripNotContiguous`、
`UncoveredIndices`。它们守的是「strip 记录分区必须覆盖 `indices[..]` 一次且仅一次」这条
不变量 —— 今天唯一的生产者 `WaterSurfaceMesh::build` 自己在末端断言
`cursor == cells.len()`，所以外部输入构造不出违反它的 mesh。把它们保留为**防御性
fail-closed**（而不是删掉）是有意的：`WaterSurfaceStrip` 的字段全 pub，任何绕过 `build`
的调用方（例如从磁盘读回记录、或未来把 strip 生成搬上设备）都会走到这些分支上；删掉它们
等于把「不可能」变成「未检查」。

## 7. 验证（真实运行）

### 7.1 null driver（10 项，无 GPU）

`cargo test -p prism_world_gpu --features gpu --test water_render_graph`

| 测试 | 证明什么 |
| --- | --- |
| `an_empty_surface_yields_a_pass_free_graph` | 空 mesh（含 0 字节缓冲）→ `pass_count() == 0`、`commands().passes` 为空 |
| `a_saturated_surface_records_the_strip_command_stream` | 3 strip → 7 条命令，逐条匹配 `SetPipeline` / `SetBindGroup` / `SetVertexBuffer`（size = `len·16`）/ `SetIndexBuffer`（`Uint32`，size = `len·4`）/ 3 条 `DrawIndexed` 的区间与 `base_vertex = 0` |
| `water_composes_without_clearing_colour_or_depth` | 颜色 `LoadOp::Load`、深度 `DepthLoadOp::Load`、`StoreOp::Store` |
| `every_strip_shares_one_vertex_and_one_index_binding` | 3 strip 只各绑一次顶点/索引（去重生效） |
| `aliased_buffers_and_textures_are_rejected` | 索引=顶点、uniform=顶点、颜色=深度 三种别名各自具名拒绝 |
| `each_budget_dimension_rejects_one_unit_over` | 四维各「−1」被拒，且「恰好等于」被准入 |
| `degenerate_budgets_admit_nothing` | 四维取 0 各自报 `Degenerate*` |
| `buffers_must_be_big_enough_aligned_and_present` | 未对齐（+1 / +2）、容量不足（−16 / −4）、0 字节各自具名拒绝 |
| `invalid_extents_targets_and_uniforms_are_rejected` | 宽 0 / 高 0 / 2 层；`mip_levels = 0`；`array_layers = 2`；两块 uniform 为 0 字节 |
| `command_count_prices_a_frame_without_building_one` | 闭式 `4 + N`，含 `u64::MAX` 饱和 |

### 7.2 实卡读回（2 项，Apple M2 / Metal / IntegratedGpu）

`cargo test -p prism_world_gpu --features gpu --test water_render_graph_gpu -- --nocapture`

一帧的水面：2 条 reach（各 2 格）× 4 格湿样本，实测
**`vertices 9 / indices 24 / strips 2`**，覆盖 `x 0..2000 mm`、`z 0..2000 mm`、`height 2500 mm`。
9 个顶点覆盖 16 个 quad 角点 —— 4 个格子共享 9 个 lattice 角点，焊接确实进了设备缓冲。

- `recorded_water_commands_paint_only_the_surface`：pre-pass 把颜色清成红、深度清成 1.0，
  然后**回放录制出的水面 pass**（真实着色器：毫米 ABI 直接进正交裁剪空间，
  `z = 0.5 − height_mm/10000`）。判据：
  - 水面矩形中心 `(40,24) = [0, 0, 255, 255]` → 水面画上去了，且 alpha 被写
  - 四个角 `(2,2)/(61,2)/(2,61)/(61,61)` 仍是红 `[255,0,0,255]` → **颜色是 `Load` 不是 `Clear`**
    （若 `Clear`，矩形外会是清除色，不再是前序 pass 的红）
- `water_respects_depth_written_before_it`：pre-pass 额外用 `Less` + 写深度的 pipeline 画一块
  「陆地」四边形（`height_hi + 2000 mm`，即 z 比任何水面顶点都近），覆盖水面矩形左半。
  判据：`(36,24) = [255,0,0,255]` 左半仍是陆地（深度测试真的挡住了水面），
  `(44,24) = [0,0,255,255]` 右半水面照常画 —— 两条断言合起来把「深度 `Load` + test」与
  「深度 `Clear` 掉陆地」区分开。

没有 adapter 时两个测试都 `eprintln!` 后干净跳过；有 adapter 但不是硬件时 `assert` 失败
（`context.evidence().is_hardware()`），所以「过」永远意味着真的在 GPU 上跑过。

### 7.3 回归

```text
CARGO_TARGET_DIR=/private/tmp/prism-t-wrg cargo test -p prism_world_gpu \
  --features planet_terrain_rhi --offline
  → 34 个 test target + doctests：passed = 642, failed = 0
```

基线 630 → **+12**（本切片 10 + 2），既有 target 逐项不变。`cargo fmt -p prism_world_gpu --
--check` 无法在 workspace 级别运行（见下），改为逐文件 `rustfmt --check`：三个新文件退出 0。

## 8. 未完成边界

| 项 | 现状 | 缺口 |
| --- | --- | --- |
| **shader / pipeline** | 由调用方提供，图只给合同（§4） | 没有设备侧的 pipeline 校验；`LessEqual` + 不写深度 + 不剔除只能靠文档与测试保证 |
| **透明排序** | 无 | 水面之间按 draw 顺序叠加，不自遮挡，也不做 back-to-front 排序；需要 OIT 或深度预通道 |
| **strip 缓冲** | 不绑定（声明期消费） | 若将来把 strip 判定搬上设备（例如按视锥剔除整条 reach），需要一个真实绑定的 strip 缓冲与一条间接路径 |
| **不可达的 5 个错误变体** | 保留为防御 | 今天没有生产者能触发，只能靠「绕过 `build`」的调用方（读回记录、设备侧生成）在未来覆盖 |
| **水面帧计划** | 无 | 没有 `planet_terrain_frame` 那种「选择 + 预算 + 驻留联动」的上层：水面没有视锥剔除、没有 LOD、没有按 chunk 分块 |
| **多 LOD / 变宽** | 无 | 沿用 `water_surface` 的单分辨率 lattice（见 `water_surface_geometry_zh.md` §10） |
| **CPU fallback** | 无 | 与地形不同，没有「无设备也能算出同一帧」的孪生；水面是纯 GPU 呈现，缺设备就是不画 |
| **多 pass 分块** | 无 | 一帧一个 pass；超大水面（一次提交无法容纳的顶点字节）需要按 chunk 拆多个图 |

## 9. 多维质量评估

| 维度 | 现状 | 依据 / 取舍 |
| --- | --- | --- |
| 性能 | 满足 | 命令流闭式 `4 + N`，绑定是帧不变量（N 条 draw 共用 2 次绑定）；`plan_frame` 纯函数、零分配、零 `clone`（只吃切片）；不存在空水面下的任何导入 |
| 效果 | 满足 | 实卡判据能区分「画上去了」与「没画」、「叠加」与「刷掉」、「深度挡住」与「深度被清」；单位置三条判据互不掩盖 |
| 易用性 | 部分 | 一个函数 + 一个结构体入参；**缺口**：不提供 shader，调用方要自己写「毫米 ABI → 裁剪空间」的 vertex 入口（今天只有测试里那份参考实现，没有成为生产资产） |
| 易维护性 | 满足 | 单一文件、单一职责（声明图）；`plan_frame` 与 `emit_pass` 分离，前者可单测、后者只有一次 `try_add_raster_pass`；错误 22 变体各自可定位 |
| 易拓展性 | 部分 | 加一维预算或一种 strip 种类是局部的；**未覆盖**：间接绘制、水面帧计划、多 LOD（§8），其中间接路径会重写 §2 的整条命令流模型 |
| 易迭代性 | 满足 | 纯新增：`lib.rs` 只加一行 `pub mod`，`Cargo.toml` 只加两个 `[[test]]`，既有 630 项测试未动 |
| 健壮性 | 满足 | 全部 `Result`；22 个具名变体；8 级校验全部在改图之前；拒绝路径零写入；四维预算差一即拒、不截断 |
| 安全 | 满足 | `#![forbid(unsafe_code)]` 延续自 crate；`u32`/`usize`/`u64` 互转全走 `try_from`；导入缓冲的 size 用 `NonZeroU64`（0 字节在非空水面下先被 `EmptyBuffer` 拒掉，不会退化成「整个缓冲」的语义） |

### 9.1 关键取舍

- **偏向「strip 即 draw」牺牲「少 draw call」**：保留 ABI 的绘制单位，让 `reach`/`pond`
  身份在命令流里可见，代价是 N 条 draw 而不是 1 条。合批需要间接记录，而间接记录的
  权威来源应当是生产者（`water_surface`）而不是这个声明层。
- **偏向「合成」牺牲「自足」**：颜色与深度都 `Load`，图假定前序 pass 已经建立了帧状态。
  代价是它不能被当作一帧里的第一个 pass 单独跑（那时目标内容未定义）；收益是它不会抹掉
  任何人的结果，这正是叠加层该有的语义。
- **偏向「不写深度」牺牲「自遮挡」**：薄层水面写深度会立刻换来「后画的水面被先画的水面
  剔除」的伪影，而今天没有多层水体，所以先去掉这个陷阱。
- **偏向「显式拒」牺牲「尽力画」**：0 预算、别名、未对齐、容量不足全部具名拒绝，而不是
  退化成「画个大概」。一次拒绝不留下半个 pass。
- **已知未覆盖项**：§8 全表。

> 为什么不是 `cargo fmt -p … --check`：`cargo fmt` 内部走 `cargo metadata`，而并行开发期间
> `pkg/prism_world_frame/Cargo.toml`（另一个 agent 正在建的 crate）把 `[lints] workspace = true`
> 与 `[lints.rust] unsafe_code = "forbid"` 写在了一起，workspace manifest 解析直接失败，
> 任何 `cargo metadata` 都起不来。这不改变格式结论 —— `rustfmt --check` 与 `cargo fmt`
> 读同一份根 `rustfmt.toml`、同一个 rustfmt 版本，逐个文件检查等价。同一时刻 `cargo clippy`
> 也被这条 manifest 挡住，结论同上：不是本切片的诊断。
