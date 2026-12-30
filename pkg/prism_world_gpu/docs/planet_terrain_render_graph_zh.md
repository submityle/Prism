# 行星地形 → render graph 接缝

## 状态

`planet_terrain_rhi` feature 下的 `PlanetTerrainRhiCache` 负责"哪些瓦片驻留 GPU、
每个瓦片的 indexed draw 范围是什么"；本模块的 `build_planet_terrain_render_graph`
负责"这一帧如何把这些 draw 变成可编译、可执行的 `prism_render_graph` pass"。
两者之间只有只读句柄与范围传递，没有第二份绘制逻辑。

已实现：单 pass 图声明、**多 tile 合批（每缓冲一次绑定）**、可选 indexed indirect
（`multi_draw_indirect`）、imported 资源与管线/绑定组句柄、frustum 整行星剔除、
空可见集空图、全部尺寸/范围/三项预算 fail-closed 校验。

未实现：`prism_render_scene`/产品帧调度接线、材质与绑定组布局所有权、LOD
transition 几何、GPU vertex morph、跨 sector origin、MSAA、多绘制流。

## 契约边界

- 本模块不分配、不创建、不上传、不提交、不回收任何后端对象；所有 buffer /
  texture / pipeline / bind group 身份都来自调用方将要录制该图的同一设备。
- 唯一持有的 GPU 侧事实是 imported 句柄；矩阵内容、绑定组内容、采样器、
  shader 入口、深度比较函数都由录制方决定。
- `RenderGraph` 是 record-only 的：调用方必须在同一设备上 `record`，并在提交
  完成前保持每个原生资源存活。
- 空可见集或行星整体位于单个 frustum 平面外侧时返回 **0 pass 的合法空图**，
  这不是错误 —— 产品帧不应为一个被剔除的星球付出错误处理路径。
- 校验全部发生在第一次图变更之前，因此失败不会留下半构建的图。

## 图结构

```
RenderGraph(extent)
├── import_texture  colour  (imported, 内容由前序 pass 写)
├── import_texture  depth   (imported, 内容由前序 opaque pass 写)
├── import_buffer   view-projection uniform   (read_uniform)
├── import_buffer   planet uniform            (read_uniform)
├── import_buffer   group[g].vertex           (read_vertex, 每唯一物理缓冲一次)
├── import_buffer   group[g].index            (read_index,  每唯一物理缓冲一次)
├── import_buffer   indirect arguments        (read_indirect, 仅 indirect 形式)
└── raster pass "planet terrain tiles" (PassFlags::NEVER_CULL)
    ├── colour: color_attachment(handle)          // 版本链，交回新的写句柄
    ├── depth : depth_attachment_load(DepthLoadOp::Load)
    └── commands: set_render_pipeline
                 set_render_bind_group(0, bind_group)
                 每 group → set_vertex_buffer / set_index_buffer
                            然后 merged ? draw_indexed(合并 span)
                                          : 每 tile draw_indexed
                            （indirect 形式：组内 ≥2 tile 时 multi_draw_indirect）
```

## 合批与闭式

同一段连续 tile（按 `TileKey` 升序）若 **vertex 与 index 两个 BufferId 都相同**，
就属于同一个 batch group：缓冲只绑定一次，然后

- 组内 index span 首尾相接（`prev.end == next.start`）→ 合成一条 draw；
- 否则组内仍每 tile 一条 draw，但只绑定一次缓冲。

命令数是闭式 `2 + 2·G + D`（G = 组数，D = 组内 draw 数之和）：

| 布局 | G | D | 命令数 |
| --- | --- | --- | --- |
| 逐 tile 独占缓冲（未池化，N tile） | N | N | `2 + 3N` |
| 全池化、span 连续（N tile） | 1 | 1 | `5` |
| 全池化、span 不连续（N tile） | 1 | N | `2 + 2 + N` |

`planet_terrain_batch_plan(&tiles)` 在图之前算出同一闭式（`command_count`、
`indirect_command_count = 2 + 3·G`、`unique_buffers`、`indirect_records`），
调用方可以先给一帧定价再决定是否 lower。indirect 形式的记录布局是**一 tile
一条 20 字节记录、按 tile 升序**，组内记录连续，所以第 g 组第 t 个 tile 的
偏移是 `args.offset + 20·(first_tile + t)`；记录内容由调用方写入（本模块不
上传），模块只校验 `args.buffer.bytes` 覆盖到最后一个大组末尾。

绘制顺序严格按 `TileKey` 升序，与 cache 的驻留顺序一致；缓冲按 `BTreeMap`
的 `BufferId` 升序 import，因此同一帧重复构建得到同一条命令流（含 `f32::to_bits`
层面的可复现性，见 `text/unit/planet_terrain_batching.rs`）。

深度用 `Load` 而非 `Clear`：地形是 opaque 几何，必须与更早写入的不透明物
体竞争深度；若这里清空，前后景遮挡关系会随 pass 顺序漂移。

## 校验（全部在改图之前）

| 类别 | 拒绝条件 |
| --- | --- |
| extent | 宽/高为 0，或不只 1 层 |
| 目标 | 非 D2、`mip_level_count == 0`、缺 `RENDER_ATTACHMENT`、`array_layers != 1`、colour 与 depth 是同一物理纹理 |
| buffer | 声明字节为 0；index buffer 字节不是 4 的倍数 |
| tile 顺序 | 非严格升序（`UnsortedTiles`）、重复（`DuplicateTile`） |
| tile 范围 | `range.key` 与 `tile` 不一致；index 范围为空；单 tile 组里 `indices.start != 0`；`end > bytes/4`；vertex `end > bytes/32` |
| 合批 | 组内 index span 与前驱重叠（`OverlappingBatchSpans`）；同一物理 buffer 出现在不该共享的组/槽（`AliasedBuffer`）；被允许共享但两次声明的字节数不同（`BufferSizeMismatch`） |
| 身份 | 两个不同角色复用同一物理 buffer id（`AliasedBuffer`） |
| 行星 | centre 非有限，或 radius 非有限/为负 |
| 预算 | `max_draws == 0`、`max_unique_buffers == 0`、`max_indirect_records == 0`、`tiles.len() > max_draws`、唯一缓冲数超额、indirect 记录数超额、`max_buffer_bytes` 超出 |
| indirect | 参数缓冲不足以覆盖记录的 tile 数（`IndirectArgsOutOfBounds`） |

`indices.start` 在单 tile 组里必须是 0：一个独占缓冲的 tile 没有池内偏移语义，
非零起点只可能来自绑定 offset，而模块不生成绑定偏移。位于 ≥2 tile 的 batch
group 里则允许非零起点 —— 那正是池成员声明自己在共享索引缓冲里切片的方式。
这两条合起来保证「逐 tile 版本合法的输入仍然合法，池化输入只在能逐位对齐
span 时才被接受」。

三项预算是三个独立维度，彼此不能替代：`max_draws` 约束 tile 数，
`max_unique_buffers` 约束物理缓冲数（池化后应随唯一缓冲增长而非 tile 数），
`max_indirect_records` 约束间接记录数（= 各共享组的 tile 总数，两种形式都检查，
因为一份 plan 无法知道自己会不会被 indirect 化）。

## 分配

每帧唯一的堆分配是随 `'static` execute 闭包移动的 group 列表 `Vec`（每组一个
`Vec<Range<u32>>` 存组内 draw span，全部 `try_reserve_exact` 预留在
`max_draws` 之内）。`Exec: FnOnce + 'static`
的约束使得闭包无法借用调用方的 `&[tiles]`，把已校验的绘制列表搬进闭包是
最省的方案。tile 遍历、校验、别名检测均无分配（别名检测用一次有界
`Vec<(&'static str, BufferId)>` 排序）。

## 验证

- 空 driver：`text/integration/planet_terrain_render_graph.rs`（11 项）覆盖
  命令序列、附件与 load op、空集/剔除空图、每类 fail-closed 拒绝，以及
  `pooled_tiles_batch_one_binding_and_one_draw_with_an_identical_union`：
  3 个池化 tile → 5 条命令（2 + 2·1 + 1）、单次 `DrawIndexed{0..18}`、
  `(buffer, first, count)` 并集等于逐 tile 版本、indirect 形式恰一条
  `MultiDrawIndirect{offset: 0, count: 3, stride: 20}`。
- 单元：`text/unit/planet_terrain_batching.rs`（6 项）——闭式与分组、
  不共享即回退逐 tile、部分共享 fail-closed、两遍逐字段（含 `f32::to_bits`）
  相同、三项预算各减一被拒、稀疏 span 的 indirect 记录与参数越界；
  `text/unit/planet_terrain_frame.rs::chained_budgets_bind_batching_and_reject_one_below_admission`
  在帧层验证同一组预算，且每次拒绝后 `(generation, resident_bytes, band_count)`
  不变。
- 真实 Metal：`text/integration/planet_terrain_render_graph_gpu.rs`（3 项）
  把图录制出的命令流经最小 native replay 提交并读回 64² RGBA8，验证覆盖与
  深度正确性；`pooled_tiles_batch_byte_identically_on_metal` 用同一场景分别
  以逐 tile（8 命令）与池化合批（5 命令）渲染，断言两次 64² RGBA8
  **逐字节相同**；另一项用真实 cache 输出经 `from_cache_tile` 建图并核对绑定
  字节。无适配器时跳过并打印证据，软件适配器直接失败。

## 决策记录

- **继续用手写错误类型而非 `thiserror`**：本 crate 没有该依赖，而写集外的
  `Cargo.lock` 正被并行修改；`PlanetTerrainRhiError`/`PlacementRenderBridgeError`
  已有同构手写 `Display`/`Error` 实现，保持一致。
- **把 bounds 与 frustum 折进 `PlanetTerrainFrame`**：三者同属"这一帧的相机/
  行星/可见性"，合并后构建函数是 6 个参数而不是 8 个，也避免调用方把 bounds
  和 frustum 传错配对。
- **合批只吃「相邻 + 同 buffer 对」的运行段**：非相邻 tile 共享同一缓冲
  （A、B、A）会让一条已绑定缓冲的流在中间被迫换回来，语义上等价于把不同角色
  混进同一物理缓冲，因此按 `AliasedBuffer` fail-closed，而不是默默拆组 ——
  违反「共享缓冲对只服务一段连续 tile」的池是 cache 侧的错误，不该由图静默
  兼容。判断用 `(vertex BufferId, index BufferId)` 全等，不看字节数：既有
  别名测试正是「同字节数的两个 index 角色复用同一 buffer」，按字节判会让它
  通过。
- **合批不改变可见结果，因此不需要像素开关**：合并后的 draw 覆盖组内
  `min(start)..max(end)`，前提是 span 连续且互不重叠；不连续时仍逐 tile 发
  draw，所以「合并」与「不合并」画的是同一组 (buffer, first, count) 三元组，
  null driver 下可直接断言并集相等，Metal 下断言逐字节相等。
- **indirect 一 tile 一条记录而不是一段一条**：`draw_indexed_indirect` 的
  记录里只有 `first_index`/`index_count`，无法表达「多条不连续 span」；
  一 tile 一记录让稀疏 span 也能一次 `multi_draw_indirect` 提交，代价是记录
  数 = tile 数，所以 `max_indirect_records` 是独立预算而不是 `max_draws` 的
  别名。`prism_render_graph` 已支持 indirect（`read_indirect` +
  `multi_draw_indirect`，记录 20 字节、stride 必须紧排），因此没有新造 API。
- **单 pass + 单 pipeline + 单 bind group**：cache 的每个 tile 共享同一材质，
  per-tile 差异只在 vertex/index buffer 与范围；拆多 pass 只会引入无谓的附件
  切换。若将来需要分层材质，应在 cache 侧按 material 分组，而不是在这里猜。
