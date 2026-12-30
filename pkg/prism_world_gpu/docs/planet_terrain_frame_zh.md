# 行星地形 → 每帧渲染计划

## 状态

`planet_terrain_rhi` feature 下的三块已发货能力各管一段：
`PlanetTerrainRhiCache` 管"哪些网格驻留 GPU"，`TerrainLodMorphResidency` 管"哪些
接缝有 morph band 可缝合"，`build_planet_terrain_render_graph` 管"给定一份已决定
的 tile 列表如何变成可编译的 pass"。中间缺的正是"这一帧到底画哪些 tile"。

本模块 `planet_terrain_frame` 就是这一段：输入一帧相机、可见性候选、驻留绘制、
morph 驻留账本与预算，输出 `PlanetTerrainFramePlan`（选择集 + 图 + 统计），并且
**复用**既有 lowering，不复制任何命令流逻辑。

已实现：显式且确定性的选择规则（视锥 / 距离 / LOD / 遮挡四级剔除，逐条计数）、三类
合法空帧、morph 接缝准入与两种降级语义、七项预算在建图之前 fail-closed、命令流
恒为 `0` 或闭式 `2 + 2·G + D`（未池化时即 `2 + 3N`）、同输入两遍逐字段相同。第四级遮挡是可选的：只有调用方提供为本帧
相机构建的 `TerrainOcclusionPyramid` 时才运行，见
[`terrain_occlusion_zh.md`](terrain_occlusion_zh.md)。

未实现（边界）：不接 `prism_render_*` 产品帧调度；不做候选优先级/抢占（预算不足
即拒，不截断）；不分配、不上传、不提交任何后端对象；不实现 GPU vertex morph 本身，
只使用其驻留账本。

## 契约边界

- 计划是**纯 CPU** 的：不取设备、不建 GPU 对象。`&PlanetTerrainRhiCache` 与
  `&TerrainLodMorphResidency` 都不出现——调用方用
  `PlanetTerrainTileDraw::from_cache_tile` 把驻留 tile 变成 `&[PlanetTerrainTileDraw]`
  传进来，因此纯主机（null driver）测试不需要任何 GPU。
- "拒绝时零改动"是**结构性质**而非承诺：输入只有共享引用与 `Copy` 值，账本按值
  借用不可变，所以规划路径上不存在可写的缓存状态。
- 图里唯一的 GPU 事实仍是 imported 句柄；管线/绑定组由调用方给。
- 空帧（无候选 / 全剔除 / 行星整体在单个 frustum 平面外）返回**0 pass 的合法空图**，
  不是错误。

## 选择规则

候选必须按 `TileKey` 严格升序且不重复（否则 `UnsortedCandidates` /
`DuplicateCandidate`）。逐候选、按序、只判一次，命中第一条规则即停：

| 序 | 规则 | 判据 | 计数 |
| --- | --- | --- | --- |
| 0 | 行星整行剔除 | `planet_outside_frustum(bounds, frustum)` | `stats.planet_culled` |
| 1 | 视锥 | 任一平面 `signed_distance(center) < -radius` | `culled_frustum` |
| 2 | 距离 | 球面距离 `max(0, |center - camera| - radius) > max_distance` | `culled_distance` |
| 3 | LOD | `lod > policy.max_lod` 或 `screen_error > policy.max_screen_error` | `culled_lod` |
| 4 | 遮挡（可选） | `pyramid.occludes(center, radius).occluded`：某个 cell 完整包含球的角度矩形，且该 cell 的实体入口在球最近点之前 | `culled_occlusion` |

幸存者按 `TileKey` 升序成为选择集（与 lowering 的严格升序前置条件一致），因此

```
stats.candidates == culled_frustum + culled_distance + culled_lod
                 + culled_occlusion + stats.admitted
```

`admitted == draws`，除非 `DropUnmorphedTiles` 丢掉了有缺失 band 的 tile，此时
`admitted == draws + dropped_tiles`。`PlanetTerrainFrameStats::rejected()` 给出四路之和，
`partitions()` 直接断言这条恒等式，调用方与测试都无需自己重算。

遮挡规则只接受能证明的剔除，不确定一律保留；没有金字塔时这一路恒为 0，行为与接入前
逐字段相同。两个入口的区别仅此一项：

```rust
plan_planet_terrain_frame(input, residency)                        // 无遮挡
plan_planet_terrain_frame_occluded(input, residency, Option<&TerrainOcclusionPyramid>)
```

行星门在逐候选规则**之前**：整体被一个平面剔除时不会同时累加逐候选计数
（`planet_culled = true`，四个 culled 计数均为 0，`draws = 0`、`admitted = 0`，0 pass）。

三类空帧的差别只在"为什么空"，产出完全一致：`outcome = Empty`、`graph` 存在且
0 pass、`buffer_bytes = 0`、`command_count = 0`。空选择不导入任何 buffer，因此也
不记两块帧 uniform 的账（这是与"满帧 96 B 起"的唯一差别）。

## 图结构与命令流

选择集按 `TileKey` 升序交给 `build_planet_terrain_render_graph`，图与既有实现完全
同构：单 raster pass `"planet terrain tiles"`、`PassFlags::NEVER_CULL`、命令流

```
SetPipeline, SetBindGroup(0)
后接每 group 2 条：SetVertexBuffer, SetIndexBuffer
然后该组 merged 组 1 条 DrawIndexed，否则每 tile 1 条 DrawIndexed
```

同一段连续 tile 若 vertex 与 index 两个 BufferId 都相同就合并成一个 group，
所以未池化选择集仍是 `2 + 3N`，全池化连续选择集只需 `5` 条。`stats.command_count`
取自 `planet_terrain_batch_plan(&draws)` 的 `command_count`（`graph.pass_count() == 0`
时为 `0`），`stats.batch_groups` 与 `stats.indirect_records` 同时给出组数与间接
记录数（= 各共享组的 tile 总数），调用方可据此判断池化是否生效；`NeedResidency`
时无图，计数为 `0`，但 `stats.draws` 仍报告**意图**（将被绘制的 tile 数），便于
调用方决定补哪些 band。

## 驻留联动与降级语义

对每个选中 tile `T` 与每个 `TileEdge`，需要 band 当且仅当
`T.neighbor(edge)` **未**入选（不是同 LOD 接缝）且 `T.coarser_neighbor(edge)`
**已**入选（`T` 是细侧）。要求键为 `TerrainLodMorphBandKey::new(T, edge)`，必须
已经被 `TerrainLodMorphResidency` 准入。

缺 band 时由 `PlanetTerrainSeamPolicy` 显式决定，**从不静默丢边**：

| 策略 | 结果 | 输出 |
| --- | --- | --- |
| `RequireResidency` | `NeedResidency` | 保留意图选择集、`missing_bands` 全列、`graph = None`、`command_count = 0`、`stats.missing_bands > 0` |
| `DropUnmorphedTiles` | `Degraded` | 丢掉"有任一缺失 band"的 tile（整块丢，不丢单边），其余建图；`dropped_tiles` 与 `stats.dropped_tiles` 显式计数 |

降级是**不动点**迭代的：丢掉细侧 tile 会让它原本的接缝消失，也可能让别的边从
"跨 LOD 接缝"变成"同 LOD 接缝"，因此每轮重算接缝需求，直到没有新的缺失 band。
全部 tile 都被丢掉时仍是合法帧：`outcome = Degraded`、0 pass、0 字节。

`stats.morph_bands` / `stats.morph_bytes` 只统计本帧实际需要且已驻留的 band
（去重，按 `(owner, edge_rank)` 顺序），`morph_bytes` 与账本口径一致。

## 校验（全部在建图之前）

顺序即优先级，全部 fail-closed，且都不触碰缓存：

| 顺序 | 条件 | 错误 |
| --- | --- | --- |
| 1 | `max_draws == 0` | `DegenerateDrawBudget { max_draws }` |
| 1b | `max_unique_buffers == 0` | `Graph(DegenerateBufferBudget { max_unique_buffers })` |
| 1c | `max_indirect_records == 0` | `Graph(DegenerateIndirectBudget { max_indirect_records })` |
| 2 | `candidates.len() > max_selection_work` | `SelectionWorkExceeded { candidates, limit }` |
| 3 | 相机任一轴非有限 | `InvalidCamera { camera }` |
| 3b | 金字塔相机与帧相机不等 | `OcclusionCameraMismatch { pyramid, camera }` |
| 4 | 候选列表非严格升序 / 重复 / 字段非法 | `UnsortedCandidates { index }` / `DuplicateCandidate { tile }` / `InvalidCandidate { tile }` |
| 5 | 驻留列表非严格升序 / 重复 | `UnsortedResident { index }` / `DuplicateResident { tile }` |
| 6 | 选中 tile 在驻留列表里找不到 | `MissingResidentTile { tile }` |
| 7 | 遮挡查询数 `> max_occlusion_queries`（逐次累加，超限即停） | `OcclusionQueryBudgetExceeded { queries, limit }` |
| 7b | 意图绘制数 `> max_draws` | `DrawBudgetExceeded { draws, limit }` |
| 8 | 需要驻留（`RequireResidency`） | 非错误：`NeedResidency` |
| 9 | 需要 band 字节 `> max_morph_bytes` | `MorphBudgetExceeded { bytes, limit }` |
| 10 | `64 + 32 + Σ(vertex + index)`（每个唯一物理缓冲只计一次）字节 `> max_buffer_bytes` | `BufferBudgetExceeded { bytes, limit }` |
| 10b | 唯一物理缓冲数 `> max_unique_buffers`，或间接记录数 `> max_indirect_records`（两种 lowering 形式都检查） | `Graph(UniqueBufferBudgetExceeded { .. })` / `Graph(IndirectRecordBudgetExceeded { .. })` |
| 11 | lowering 自身的全部校验 | `Graph(PlanetTerrainRenderGraphError)` |

候选字段合法性：`center` 三轴有限、`radius` 有限且 `>= 0`、`screen_error` 非 NaN 且
`>= 0`、`max_distance` 非 NaN 且 `>= 0`。`max_distance = f32::INFINITY` 合法，表示
"无距离上限"；只有 NaN 与负数会让比较失去确定性，因此只有它们被判非法。

字节口径与 lowering 完全一致（`view_projection` 64 B + `planet` 32 B + 每个**唯一**
物理缓冲的 `bytes` 一次），否则计划里的预算会与图里的预算成为第二套真相；池化帧
因此只为一份池付费，而不是每个 tile 付一次。

## 验证

纯主机（null driver，`text/unit/planet_terrain_frame.rs`，14 项）：

- 满帧：1 pass、`2 + 3N` 命令、preamble 与 per-tile 三元组的 handle/slot/range 逐项断言。
- 池化满帧（`chained_budgets_bind_batching_and_reject_one_below_admission`）：
  3 个共享池的 tile → `batch_groups = 1`、`indirect_records = 3`、`command_count = 5`
  且录制流恰 5 条；`max_draws` / `max_unique_buffers` / `max_indirect_records`
  各取"准入值 − 1"被拒（后两者以 `Graph(..)` 呈现），每次拒绝后
  `(generation, resident_bytes, band_count)` 与拒绝前完全相同。
- 空候选 / 全剔除 / 行星单平面外：0 pass、0 命令、0 字节，`outcome = Empty`。
- 同输入两遍：`outcome` / `selection` / `missing_bands` / `dropped_tiles` / `stats`
  及录制后的 `(pass_count, 每 pass 命令数)` 全等。
- 五项预算各取"准入值 − 1"被拒，且 `(generation, resident_bytes, band_count)`
  与拒绝前完全相同。
- 缺 band → `NeedResidency`（意图集完整、无图、0 命令、账本不变）；补 band 后同
  输入再跑 → `Planned`、`morph_bands = 1`、1 pass。
- 降级策略丢细侧、保留粗侧，`dropped_tiles = [细侧]`。
- 畸形输入（降序候选、重复候选、NaN 屏幕误差、降序驻留）全部 fail-closed。

遮挡（`text/unit/terrain_occlusion.rs` 13 项 + 本文件新增 7 项）：

- 被真实挡住的瓦片剔除、贴着遮挡体轮廓边缘但确实可见的瓦片保留（后者先用独立 oracle
  证明"看得到"再断言"没被剔"，误杀为零）；`culled_occlusion` / `occlusion_queries` /
  `admitted` / `occluders` 逐项断言，`draws` 从 2 降到 1。
- 五路计数在"视锥/距离/LOD/遮挡/通过各一个"的构造输入下恒等于候选数，空集也成立。
- 查询预算取"准入值 − 1"被拒，`(generation, resident_bytes, band_count)` 不变。
- 被遮挡的邻居仍让细侧欠一条 morph band：`RequireResidency` → `NeedResidency` 且
  `missing_bands` 恰为 `(细侧, East)`；`DropUnmorphedTiles` → `Degraded`、
  `dropped_tiles == [细侧]`、单 pass。
- 金字塔相机与帧相机不等被拒。

实卡（`text/integration/planet_terrain_frame_gpu.rs`，Apple M2 / Metal）：计划产出的
图经 native replay 提交，64² RGBA8 读回中心像素由近 tile 胜出、四角由远 tile 覆盖；
另一项用真实 `PlanetTerrainRhiCache`，把 `max_buffer_bytes` 设为 `1` 触发拒绝断言
`cache.stats()` 与 morph 账本 `(generation, resident_bytes, band_count)` 零变化，
随后按默认预算重规划得到满帧。

## 决策记录

1. **传 `&[PlanetTerrainTileDraw]` 而不是 `&PlanetTerrainRhiCache`**：`PlanetTerrainTile`
   的构造函数是私有的，只有 cache 能产出；而计划需要能在 null driver 下纯主机执行。
   由调用方 `from_cache_tile` 转换，既保留了唯一一套"从缓存取字节"的真相，也让
   计划与设备解耦。
2. **预算不足就拒，不截断**：截断会让"这一帧画了什么"依赖预算的偶然值，且需要一套
   优先级/置换策略（等于第二个选择器）。拒绝让调用方显式决定降级。
3. **`NeedResidency` 保留意图选择集**：调用方需要知道"补完 band 就能画这些"，若返回
   空集会丢掉补驻留的直接依据。
4. **降级整块丢 tile**：只丢一条边等于让 tile 用着一侧未 morph 的接缝继续画，正是
   需求禁止的"静默丢边"。
5. **空选择不记帧 uniform 字节**：空帧的图在导入任何 buffer 之前就短路返回，计划
   记 96 B 会凭空造出一笔图并不支付的成本。
6. **`max_distance = INFINITY` 合法**：这是"无距离上限"的自然写法，强制有限值会逼
   调用方编一个魔法数；只有 NaN/负值让比较不确定。
7. **遮挡走第二个入口而不是给输入结构加字段**：`PlanetTerrainFramePlanInput` 是 `pub`
   结构字面量，加字段会让所有既有构造点（含非本切片的集成测试）编译失败；`_occluded`
   变体让"没有遮挡"保持零改动，也让"必须为本帧相机构建金字塔"这条约束写在签名上。
8. **遮挡排在 LOD 之后**：被 LOD 剔除的瓦片不可能因为遮挡而改变结论，先跑更便宜的规则
   可以让遮挡查询数只与"真正可能绘制"的候选数同阶，预算更好解释。
