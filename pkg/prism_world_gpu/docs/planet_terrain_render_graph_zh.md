# 行星地形 → render graph 接缝

## 状态

`planet_terrain_rhi` feature 下的 `PlanetTerrainRhiCache` 负责"哪些瓦片驻留 GPU、
每个瓦片的 indexed draw 范围是什么"；本模块的 `build_planet_terrain_render_graph`
负责"这一帧如何把这些 draw 变成可编译、可执行的 `prism_render_graph` pass"。
两者之间只有只读句柄与范围传递，没有第二份绘制逻辑。

已实现：单 pass 图声明、per-tile indexed draw、imported 资源与管线/绑定组句柄、
frustum 整行星剔除、空可见集空图、全部尺寸/范围/预算 fail-closed 校验。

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
├── import_buffer   tile[i].vertex            (read_vertex)
├── import_buffer   tile[i].index             (read_index)
└── raster pass "planet terrain tiles" (PassFlags::NEVER_CULL)
    ├── colour: color_attachment(handle)          // 版本链，交回新的写句柄
    ├── depth : depth_attachment_load(DepthLoadOp::Load)
    └── commands: set_render_pipeline
                 set_render_bind_group(0, bind_group)
                 每 tile → set_vertex_buffer / set_index_buffer / draw_indexed
```

命令总数为 `2 + 3N`（N 为可见 tile 数）。绘制顺序严格按 `TileKey` 升序，
与 cache 的驻留顺序一致，因此同一帧重复构建得到同一条命令流。

深度用 `Load` 而非 `Clear`：地形是 opaque 几何，必须与更早写入的不透明物
体竞争深度；若这里清空，前后景遮挡关系会随 pass 顺序漂移。

## 校验（全部在改图之前）

| 类别 | 拒绝条件 |
| --- | --- |
| extent | 宽/高为 0，或不只 1 层 |
| 目标 | 非 D2、`mip_level_count == 0`、缺 `RENDER_ATTACHMENT`、`array_layers != 1`、colour 与 depth 是同一物理纹理 |
| buffer | 声明字节为 0；index buffer 字节不是 4 的倍数 |
| tile 顺序 | 非严格升序（`UnsortedTiles`）、重复（`DuplicateTile`） |
| tile 范围 | `range.key` 与 `tile` 不一致；index 范围为空；`indices.start != 0`；`end > bytes/4`；vertex `end > bytes/32` |
| 身份 | 两个不同角色复用同一物理 buffer id（`AliasedBuffer`） |
| 行星 | centre 非有限，或 radius 非有限/为负 |
| 预算 | `max_draws == 0`、`tiles.len() > max_draws`、`max_buffer_bytes` 超出 |

`indices.start` 必须是 0，因为 render graph 的 `draw_indexed` 没有 first-index
偏移语义（这是 wgpu/WebGPU 的 ABI 事实），带偏移的取值只能由调用方在
buffer binding offset 上表达。

## 分配

每帧唯一的堆分配是随 `'static` execute 闭包移动的 draw 列表 `Vec`
（`try_reserve_exact` 预留在 `max_draws` 之内）。`Exec: FnOnce + 'static`
的约束使得闭包无法借用调用方的 `&[tiles]`，把已校验的绘制列表搬进闭包是
最省的方案。tile 遍历、校验、别名检测均无分配（别名检测用一次有界
`Vec<(&'static str, BufferId)>` 排序）。

## 验证

- 空 driver：`text/integration/planet_terrain_render_graph.rs`（10 项）覆盖
  命令序列、附件与 load op、空集/剔除空图、以及每类 fail-closed 拒绝。
- 真实 Metal：`text/integration/planet_terrain_render_graph_gpu.rs`（2 项）
  把图录制出的命令流经最小 native replay 提交并读回 64² RGBA8，验证覆盖与
  深度正确性；另一项用真实 cache 输出经 `from_cache_tile` 建图并核对绑定字节。
  无适配器时跳过并打印证据，软件适配器直接失败。

## 决策记录

- **继续用手写错误类型而非 `thiserror`**：本 crate 没有该依赖，而写集外的
  `Cargo.lock` 正被并行修改；`PlanetTerrainRhiError`/`PlacementRenderBridgeError`
  已有同构手写 `Display`/`Error` 实现，保持一致。
- **把 bounds 与 frustum 折进 `PlanetTerrainFrame`**：三者同属"这一帧的相机/
  行星/可见性"，合并后构建函数是 6 个参数而不是 8 个，也避免调用方把 bounds
  和 frustum 传错配对。
- **单 pass + 单 pipeline + 单 bind group**：cache 的每个 tile 共享同一材质，
  per-tile 差异只在 vertex/index buffer 与范围；拆多 pass 只会引入无谓的附件
  切换。若将来需要分层材质，应在 cache 侧按 material 分组，而不是在这里猜。
