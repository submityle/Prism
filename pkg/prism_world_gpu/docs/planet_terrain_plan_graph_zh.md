# 帧级绘制计划 → render graph 接缝

## 状态

`frame_draw_plan` 负责"这一帧哪些瓦片/散布组活着，记录写成什么样"，
`planet_terrain_render_graph` 负责"把一份 CPU 侧 tile 列表降级成 pass"，
本模块补的是两者之间缺失的那一段：**让渲染图直接消费计划缓冲里的记录**。

`build_planet_terrain_frame_graph(extent, targets, stage, frame, plan, caps, budget)`
读 `plan_counts[0]` 作为绘制条数、把计划自己的记录缓冲按 offset 0 绑成间接源，
产出单 pass 的地形图。剔除算子选出的幸存者就是实际绘制的幸存者，中间没有
第二份绘制列表。

已实现：单 pass 图声明、一条 `MultiDrawIndirect` 承载全部记录、能力门禁、
零拷贝（`staged_bytes` 恒 0）、空集两种语义（compose 零 pass / clear 一 pass
零命令）、三项预算在建图之前 fail-closed、与兄弟入口共享的结构校验。

未实现：`prism_render_scene`/产品帧调度接线、散布段（`plan_counts[1..]`）的
消费、`multi_draw_indirect_count`（见"决策记录"）、GPU 侧二次计数。

## 契约边界

- 本模块不分配、不创建、不上传、不提交、不回收任何后端对象；记录缓冲、
  几何池、两块 uniform、两张附件、管线与绑定组全部是调用方的句柄。
- **计划缓冲是唯一的绘制真相源**。本模块不读回、不重排、不复制记录；它只从
  主机侧读 `plan_counts` 这一个计划本就公开的头部（`FrameDrawPlan::count_words`
  的产物），因此没有和设备争谁说得对的问题。
- `plan.layout.tile_capacity` 是记录槽位数，`plan_counts[0]` 是其中的活跃前缀；
  二者都进预算，因为间接绘制读的是前缀，而缓冲长度是槽位。
- 记录里的 `first_instance` 携带候选槽位号（`terrain_cull.wgsl` 的
  `records[base + 4u] = index`），所以这条路**要求设备支持非零
  `first_instance` 的间接绘制**。
- 校验全部发生在第一次图变更之前，失败不会留下半构建的图。
- 与兄弟入口的刻意差异：**不做行星整星球视锥门禁**。计划已经是对全部候选做
  过剔除的结论，CPU 侧再判一次会造出第二个真相源，两者不一致时无法判断该信
  谁。整星球可见性属于"要不要为这个星球调这条路径"的调用方决策。

## 图结构

```
RenderGraph(extent)
├── import_texture  colour  (imported, 内容由前序 pass 写)
├── import_texture  depth   (imported, 内容由前序 opaque pass 写)
├── import_buffer   view-projection uniform   (read_uniform)
├── import_buffer   planet uniform            (read_uniform)
├── import_buffer   tile vertex pool          (read_vertex)
├── import_buffer   tile index pool           (read_index)
├── import_buffer   plan records              (read_indirect, 计划自己的缓冲)
└── raster pass "planet terrain tiles (plan indirect)" (PassFlags::NEVER_CULL)
    ├── colour: color_attachment_load(clear.map_or(Load, Clear))
    ├── depth : depth_attachment_load(DepthLoadOp::Load)
    └── commands: set_render_pipeline
                 set_render_bind_group(0, bind_group)
                 set_vertex_buffer(0, pool, 0, size)
                 set_index_buffer(pool, Uint32, 0, size)
                 multi_draw_indirect(records, 0, plan_counts[0], 20)
```

空集时不是"换个形状的同一张图"，而是两张不同的图：

```
clear = None  + draws == 0  →  RenderGraph::new(extent)            // 0 pass
clear = Some(c) + draws == 0 →  pass "planet terrain tiles (plan clear)"
                                 colour: LoadOp::Clear(c)
                                 depth : DepthLoadOp::Load
                                 commands: {}                       // 0 命令
```

清空是附件操作而不是命令，所以"清空一帧"的命令数是 0 而不是 5 —— 这一点在
`PlanetTerrainPlanAdmission::command_count` 里显式编码，而不是让调用方去推断。

## 命令流闭式

非空计划恒为 **5 条命令 / 1 次绘制**，与幸存者数量无关：

```
5 = SetPipeline + SetBindGroup(0) + SetVertexBuffer + SetIndexBuffer + MultiDrawIndirect
```

对比同一份可见集的其他三种表达（N = 幸存 tile 数，G = 池化合批组数）：

| 路径 | 命令数 | 绘制数 | N = 4 | N = 64 |
| --- | --- | --- | --- | --- |
| 逐 tile（无共享缓冲） | `2 + 3N` | N | 14 | 194 |
| 池化未合并 span | `N + 4` | N | 8 | 68 |
| 池化合并 span | 5 | 1 | 5 | 5 |
| **计划 indirect（本模块）** | **5** | **1** | **5** | **5** |

计划路径与"池化合并"同为 5 条，区别在于**列表从哪来**：合并路径的列表是 CPU
算的，本模块的列表是设备写的。因此本模块的 5 与 N 无关不需要"span 恰好连续"
这个前提 —— 记录顺序与内容完全由压缩趟决定。

`planet_terrain_plan_command_count(draws)` 是同一闭式的 `const fn`，供调用方在
建图之前给一帧定价。

## 能力门禁

`PlanetTerrainPlanCaps` 三个布尔，`from_features(wgpu::Features)` 从适配器特性
构造：

| 字段 | 来源 | Apple M2 实测 |
| --- | --- | --- |
| `multi_draw_indirect` | 恒 `true`（wgpu 在 core 实现，后端无计数特性时自行展开） | `true` |
| `indirect_first_instance` | `Features::INDIRECT_FIRST_INSTANCE` | `true` |
| `multi_draw_indirect_count` | `Features::MULTI_DRAW_INDIRECT_COUNT`（DX12 / Vulkan 1.2+） | **`false`** |

`admits_plan_draw()` = 前两项都真。缺失时**显式返回错误**
（`MultiDrawIndirectUnsupported` / `IndirectFirstInstanceUnsupported`），不提供
"退回逐 tile"的 fallback：一条把 1 次间接绘制悄悄变成 N 次逐条绘制的路径，在
上层看来命令数、通过次数、性能特征全变了，而像素一样 —— 这正是最容易被误判
为"没问题"的语义漂移。要 fallback 的调用方应该改用兄弟入口，那是它的职责。

门禁在**读 extent 之前**检查：一个发不出这条命令的设备，没有资格参与给这一帧
定尺寸。

## 零拷贝

记录缓冲直接作间接源导入，`tile_segment_offset()` 恒 0：

- 计划布局是 `[瓦片段 tile_capacity × 20 B | 散布段 group_capacity × 20 B]`，
  瓦片段本来就在字节 0，所以不需要非零偏移 —— 也就绕开了驱动对间接偏移的
  对齐要求。
- 记录步长由编译期断言固定：
  `const _: () = assert!(FRAME_DRAW_PLAN_INDIRECT_BYTES == DRAW_INDEXED_INDIRECT_ARGS_SIZE as u64)`
  （20 == 20），所以计划布局与驱动 ABI 的漂移会编译失败而不是在真机上错位。
- `PlanetTerrainPlanAdmission::staged_bytes` 恒 0，并由单元测试守住：本模块
  没有任何 host 侧上传路径，`records.bytes` 只用于预算记账。
- 唯一的 host 数据是 4 字节计数词 `plan_counts[0]`，它来自计划发布时主机本来
  就持有的头部，不是回读。

## 预算

`PlanetTerrainPlanBudget` 三项，全部由 `admit()` 在建图之前检查：

- `max_tile_records`：同时约束**槽位数**与**活跃前缀**（`max(capacity, draws)`），
  因为缓冲长度和读取长度都可能成为错误来源；
- `max_indirect_bytes`：`draws × 20`；
- `max_total_bytes`：记录缓冲 + 两个几何池 + 两块 uniform
  （`64 + 32`，与兄弟入口同口径）。

三项各取"准入值 − 1"即拒（`RecordBudgetExceeded` / `IndirectBudgetExceeded` /
`TotalBudgetExceeded`），取"恰好等于准入值"通过；任一项为 0 报
`Degenerate*Budget`（一条永远不可能准入任何帧的预算，是配置错误而不是空帧）。
被拒的帧不分配、不改图。

`DEFAULT` = 16384 条记录 / 327680 条间接字节 / 512 MiB 总字节。`max_tile_records`
还需服从设备的 `max_draw_count` 之类的多绘制上限 —— wgpu 不通过
`PlanetTerrainPlanCaps` 暴露它，所以给这个预算定尺寸的调用方（也就是给计划
定 layout 的那一方）是唯一知道该上限的人，模块不猜。

## 校验顺序

```
caps.multi_draw_indirect → caps.indirect_first_instance
→ extent → colour target → depth target → bounds → 附件不得同名
→ draws ≤ tile_capacity → 记录缓冲 ≥ tile 段字节
→ budget.admit()（三条预算，含总字节）
→ 非空时四个 pool/uniform 非零
→ [空集早退] → 建图
```

`RecordBufferTooSmall` 同时表达两种不一致：缓冲与计划描述的不是同一布局，或者
缓冲短于计划自己声明的段长 —— 这两件事在字节账面上无法区分，也不影响调用方
的处理方式（都是"缓冲和计划不匹配，别用这一对"）。它在 `from_plan` 与建图入口
各查一次，因为 `PlanetTerrainPlanRecords` 的字段是公开的，调用方可以绕过
`from_plan` 字面量构造。

## 验证

- 单元：`text/unit/planet_terrain_plan_graph.rs`（21 项，null driver，无适配器）
  —— 步长等于驱动 ABI、`from_plan` 的偏移/字节/短缓冲拒绝、四种命令闭式
  （5 / `2+3N` / `N+4`）、caps 门禁（两个 flag 各自缺失即拒、
  `from_features` 三个布尔、`admits_plan_draw`）、三项预算各"恰好通过 + 减一
  即拒"、零预算 degenerate、`plan_counts[0]` 超槽位、
  `RecordBufferTooShort`、空池、附件别名、空计划非错误、空计划无需几何池、
  计数器校验先于空集早退。
- 命令流：`text/integration/planet_terrain_plan_graph.rs`（8 项）
  —— 五命令恒为 `SetPipeline / SetBindGroup{index:0} /
  SetVertexBuffer{slot:0} / SetIndexBuffer{Uint32} /
  MultiDrawIndirect{buffer: 记录缓冲, offset: 0, count: draws, stride: 20}`；
  间接源句柄就是计划缓冲的句柄（不是新导入的副本）；命令数不随幸存者数增长
  （4 → 64 条记录仍是 5 条）；空 compose 计划 0 pass；空 clear 计划 1 pass +
  `LoadOp::Clear` + 0 命令；clear 也作用于非空计划；空计划绝不重发上一帧的
  记录（`plan_counts` 归零后 `count = 0`）；同一帧两遍录制命令流全等。
- 真实 Metal：`text/integration/planet_terrain_plan_frame_gpu.rs`（4 项，Apple M2 /
  Metal / `IntegratedGpu`，`PRISM_REQUIRE_GPU=1` 下真实执行，软件适配器失败
  而非跳过）：
  - `plan_indirect_matches_per_tile_draws`：同一场景两条路径渲染 64² RGBA8，
    逐 tile **14 命令 / 4 draw** vs 计划 **5 命令 / 1 draw**，
    **0 个差异像素、最大通道差 0**；中心像素 `[242,13,128,255]`、
    最外 `[26,229,128,255]`。
  - `an_empty_plan_clears_after_a_full_frame`：先满帧（4 draw）再空帧
    （`plan_counts[0] = 0` + clear 红 `(1,0,0,1)`）→ **0 draw**，
    4096 像素全为 `[255,0,0,255]` —— 上一帧的残留记录没有被重画。
  - `an_empty_composing_plan_touches_nothing`：空 compose 计划声明 **0 pass**，
    满帧的中心与角落像素原样保留。
  - `the_capability_gate_refuses_a_device_without_the_feature`：真实设备上
    注入两个缺失能力，**2 条拒绝路径**各自命中；能力齐备时同一帧建图成功，
    实测 `PlanetTerrainPlanCaps { multi_draw_indirect: true,
    indirect_first_instance: true, multi_draw_indirect_count: false }`。

## 决策记录

- **用 `multi_draw_indirect`（host 计数）而不是 `multi_draw_indirect_count`**
  （GPU 取数）：后者需要 `Features::MULTI_DRAW_INDIRECT_COUNT`，只在 DX12 与
  Vulkan 1.2+ 可用，**Metal 没有**（Apple M2 实测 `false`），选它等于让这条路
  在目标平台上直接不可用。另外 `prism_render_graph`/`prism_render_driver` 的
  命令枚举里只有 `DrawIndexedIndirect` 与 `MultiDrawIndirect`，没有 `*_count`
  变体，而这两个 crate 是本次写集之外的并行改动面。代价是计数必须由 host
  给出，但计划本来就通过 `plan_counts` 把计数发布给 host（剔除算子的结论里
  就有它），所以没有多引入一次同步点 —— 设备不会在自己都不确定的计数上画。
- **记录里的 `first_instance` 要求 `INDIRECT_FIRST_INSTANCE`**：`terrain_cull.wgsl`
  把候选槽位号写在第 5 个字，除第 0 条外全非零。忽略它的设备会把多条记录画成
  同一个实例批次，像素上表现为"瓦片互相覆盖但都画了" —— 极难从画面上看出来。
  所以这是硬门禁而不是警告。
- **显式报错而非 fallback**：见"能力门禁"。这条路径的存在意义是把"设备选的"
  和"图上画的"钉成同一个集合；退回逐 tile 会让两者再次分叉，正好抹掉这个模块
  的语义。
- **不做行星整星球视锥门禁**：见"契约边界"。计划已是剔除权威。
- **`clear` 是 `Option<Color>` 而不是 `bool + Color`**：`None`/`Some` 直接对应
  两种合法帧语义（合成 / 独占目标），且 `None` 分支不需要一个假颜色；用
  `bool` 就必须给一个从不被读取的占位色。
- **清空也要能产出图**：空计划 + 独占目标必须产出一张"一 pass 零命令"的图，
  否则调用方没法表达"这一帧这块目标应该是清空色"。若直接返回 0 pass，上一帧
  的内容会留在目标里 —— 这正是 `an_empty_plan_clears_after_a_full_frame`
  要证明的事。
- **7 个参数**：`extent`/`targets`/`stage`/`frame`/`plan`/`caps`/`budget` 是
  七个相互独立、各自可变的输入面，折成结构体只会让调用方多写一层且丢掉文档
  位置；clippy 的 `too_many_arguments` 阈值是 8，这里恰好不触发。兄弟入口
  用 6 参是因为它不需要 `caps`（indirect 形式由参数可选决定）。
- **复用手写错误类型**：与兄弟入口一致（本 crate 无 `thiserror`，写集外
  `Cargo.lock` 正被并行修改）。结构性错误用 `Invalid { source:
  PlanetTerrainRenderGraphError }` 转发，而不是把 20 个变体复制一遍。
- **`compose` 分支必须显式写 `LoadOp::Load`**：`builder.color_attachment` 走
  SSA 默认装载策略（`Clear`），用它合成会把前序 pass 的结果整片刷掉；只有
  `color_attachment_load(handle, LoadOp::Load)` 才是"合成进既有目标"。
