# 行星地形 → 保守遮挡剔除

## 状态

`planet_terrain_rhi` feature 下的 `terrain_occlusion` 是 `planet_terrain_frame` 选择链的
第 4 级：从地形自身的高度极值派生**遮挡体**，构建一层相机角空间金字塔，对候选球做
「完全被遮挡」判定。判据只接受能证明的剔除，其余一律保留（fail-visible）：
**画错一帧只损失像素，剔错损失一个世界。**

已实现：`TerrainOccluderBody` 的两条构造路径（显式实体盒 / 从 tile 高度列派生）、
4 级角空间金字塔与独立栅格化、cap 矩形覆盖查询、构建期与帧期两套 fail-closed 预算、
与 `PlanetTerrainSeamPolicy` 不冲突的接缝语义、20 项新增回归（13 模块 + 7 帧级）。

未实现（边界）：不读 GPU 深度，不做屏幕空间 HZB 或深度预 pass；金字塔每帧重建，
没有增量更新；不接 `prism_render_*` 产品帧调度；不做可见性预测或跨帧缓存。

## 遮挡体：来源与保守性论证

`TerrainOccluderBody::from_tile_column(tile, bounds, height, solid_depth)` 把 tile 的
footprint（`bounds` 的 `X`/`Z`）从 `height.min` 向下挤出 `solid_depth`：

```
solid = [[min_x, height.min - solid_depth, min_z], [max_x, height.min, max_z]]
```

**为什么顶面是 `height.min` 而不是 `height.max`。** 高度场包围盒的顶面是最高峰，盒内
大量空间是空气（山谷），射线穿过包围盒完全不等于被挡；按包围盒剔除会直接误杀。
把体积压在 `height.min` 以下后，体积内任一点的 `y` 都 `<= height.min`，而 footprint 内
每个采样点的地表高度都 `>= height.min`，因此该体积**完全位于行星内部岩石中**（对真实
固体是欠近似，只会漏判，不会凭空判死）。

由此得到可用的判据链：射到该实体 ⟹ 沿该射线的地表必在相机与实体入口之间 ⟹
实体入口之后的任何点都不可见。于是金字塔的每个 cell 只存一个数——从相机沿该 cell
方向进入实体的**距离上界** `blocked_depth`，查询条件为

```
nearest = |center - camera| - radius >= blocked_depth
```

即候选球整体位于实体入口之后才剔除。球有任何一部分在入口之前、或射线在球内才碰到
实体，都保留。

`blocked_depth = 0` 表示"该 cell 没有任何声明"，永远不剔除；`occluders()` 只统计真正
被栅格化的实体，`skipped()` 统计落在相机背后或包住相机的实体（它们无法用角空间描述，
被跳过而不是被信任）。

## 层级判定算法

角空间网格：azimuth 自 `+Z` 转向 `+X`，elevation 高于 `XZ` 平面，两者都取
`[-π/2, π/2]`；level 0 最细，逐级两个轴各自减半。**每级独立栅格化**，不从上一级聚合
——聚合会把不同 cell 的入口上界取 max，等于用更粗的方向去代表更细的方向，保守性会
在链路里被悄悄放宽。

`rasterise` 对一个 `(body, cell)` 做三件事：

1. 求 cell 的切线平面覆盖 `TerrainCellCover`。方向 `(a, b)` 映射到 `z = 1` 平面上的
   `p = (tan a, tan b / cos a, 1)`；cell 的 `p` 像包含在以 4 个角
   `p_i = (tan a_{0,1}, y_{0,1}, 1)` 为角的轴对齐盒里（`y` 取 `tan b` 的极值再按
   `1 / cos a_max` 向外拉伸，`a_max` 是 `|a|` 最大端点）。
2. 用 slab 法求 4 条角射线进入实体的切线平面参数 `g_i`。`g` 在方向上是凸的且零次
   齐次，因此 cell 内任一方向 `v` 的入口距离 `<= max_i g_i / (cos a_max * cos b_max)`
   ——`cos a_max * cos b_max` 就是该 cell 前向余弦的下界 `forward_cosine`。
3. 只有 4 条角射线**全部**命中才写 `max_i g_i / forward_cosine`；任一未命中就不写。
   轮廓是凸锥，所以"4 条角射线全中"等价于"整个 cell 的方向都中"；反之不成立时保留
   未声明状态。

贴 `±π/2` 的 cell 直接跳过（`tan` 在该点发散，`POLE_MARGIN = 1e-3` 判定）。

查询侧把候选球化成角空间矩形：`elevation ± asin(r/d)`，
`azimuth ± asin(sin α / cos el_max)`，`el_max` 是该矩形里 `|el|` 最大的一侧，用最坏
cos 收窄半宽。从最细层到最粗层找**整格包含该矩形**的 cell（同级 finer 优先，更安全），
`nearest >= blocked_depth` 立即剔除；整条链没有命中就保留，`cell_tests` 记录测过的
层数。跨极、跨地平线、半径非正、球包住相机——一律直接可见，且不计 `cell_tests`。

这段球→角空间矩形的几何自 v0.1.0 起收在私有 `fn cap` 里（`occludes` 与它共用同一份
实现，行为逐字不变），并对外多出 `TerrainOcclusionPyramid::footprint(center, radius)
-> Option<TerrainOcclusionFootprint { min_cell, max_cell, nearest }>`：同一个 cap 的
level-0 矩形。它是给「GPU 侧剔除与主机侧剔除必须看同一格」的对照用的——对照方如果再
自己推一遍角度公式，两边比的就是两份量化而不是两条规则。`footprint` 只读，不参与
`cell_tests` 记账，也不放宽任何界。

`occludes` 的查询次数由调用方计入 `PlanetTerrainFrameStats::occlusion_queries`，预算
`PlanetTerrainFrameLimits::max_occlusion_queries` 逐次累加后比较，超限即整帧拒绝。

数值口径：本 workspace 的 `clippy.toml` 禁 `f32` 的 `sin/cos/tan/asin/atan2`（跨平台
libm 确定性），模块内统一用 `f64` 求值再收窄，并对**每个导出的界向外放宽**
`ANGLE_SLACK = 1e-5` 弧度、`forward_cosine` 乘 `1 - 1e-5`。收窄误差因此只会造成漏剔除，
不会造成误剔除。

## 预算（全部 fail-closed）

构建期 `TerrainOcclusionLimits`（`DEFAULT`：`max_bodies = 256`、
`azimuth_cells = 32`、`elevation_cells = 32`、`levels = 4`、`max_build_work = 1 << 20`）：

| 条件 | 错误 |
| --- | --- |
| 网格为奇数或 `< 4`、`max_bodies == 0`、`levels == 0` | `DegenerateLimits` |
| `levels` 超过网格允许的层数 | `LevelsTooDeep { levels, limit }` |
| 每层 `azimuth_cells * elevation_cells > 1 << 20` | `DegenerateLimits` |
| `bodies.len() > max_bodies` | `OccluderBudgetExceeded { occluders, limit }` |
| 单个 `(body, cell)` 累计超过 `max_build_work` | `BuildWorkExceeded { work, limit }` |
| 盒子/极值非有限、盒子反向、`solid_depth` 非正 | `InvalidOccluder { tile }` |
| `camera` 任一轴非有限 | `InvalidCamera { camera }` |

构建失败不返回部分金字塔：`build` 先校验预算、再逐层分配、再栅格化，任何一步失败都
丢弃整份结果。帧期另外两条：金字塔相机与帧相机不等 → `OcclusionCameraMismatch`；
查询数超 `max_occlusion_queries` → `OcclusionQueryBudgetExceeded`。两者都在改动任何
状态之前返回，`(generation, resident_bytes, band_count)` 不变。

## 与帧计划的接线

`PlanetTerrainFramePlanInput` 保持原有字段（它是 `pub` 结构字面量，加字段会破坏既有
调用方的构造），遮挡金字塔改为第二个入口的参数：

```rust
plan_planet_terrain_frame(input, residency)                       // 行为完全不变
plan_planet_terrain_frame_occluded(input, residency, Option<&TerrainOcclusionPyramid>)
```

规则顺序：行星整体门 → 视锥 → 距离 → LOD → **遮挡**。恒等式随之变为五路：

```
candidates == culled_frustum + culled_distance + culled_lod + culled_occlusion + admitted
```

`admitted == draws`，除非 `DropUnmorphedTiles` 丢掉了有缺失 band 的 tile，此时
`admitted == draws + dropped_tiles`。两者都由 `PlanetTerrainFrameStats::partitions()`
机器可查，`rejected()` 给出四路之和。

新增 stats：`culled_occlusion`（遮挡剔除数）、`occluders`（金字塔实际栅格化的实体数）、
`occlusion_queries`（本帧查询数）、`admitted`（通过全部规则的候选数）。

**接缝联动不冲突**：被遮挡剔除的 tile 不在选择集里，因此它的同 LOD 邻居若仍入选，
该邻居那条边就从"同 LOD 接缝"变成"跨 LOD 接缝"，需要 `TerrainLodMorphBandKey::new(细侧, edge)`
——这正是既有 `seam_bands` 的判定，无需为遮挡开特例。缺 band 时仍按
`RequireResidency`（`NeedResidency`，意图集完整、无图、0 命令）或 `DropUnmorphedTiles`
（`Degraded`，整块丢细侧、`dropped_tiles` 显式计数）处理，测试把两条语义都钉住。

## 验证

纯主机（null driver，不需要 GPU），`--features planet_terrain_rhi`：

- `text/unit/terrain_occlusion.rs`（13 项）：实体派生盒的上下界与 `height.min` 关系；
  畸形实体/相机/预算全部 fail-closed；`depth_range` 与 `max_elevation` 用 8 角独立复算
  对照；**对每一级每一个被声明的 cell 用 5×5 内部方向采样、与独立步进+二分的 oracle
  比对入口距离**（fixture 的 210 个 cell 全部通过，`entry <= bound`，零反例）——
  这是保守性的可执行证据，不是"我推理过"；球确实被挡时剔除（`cell_tests = 1`，
  level 0 cell 的 `blocked_depth = 179.279`，`nearest = 685.15`，余量 505.9）；贴着
  轮廓边缘但可见的球保留（oracle 先证明它真能看见，`cell_tests = 4`）；跨极/跨地平线/
  包住相机/半径非正或 NaN 全部保留；空金字塔不声明任何 cell；相机背后与包住相机的
  实体被 `skipped` 而不是被信任；构建预算取"全量工作量 − 1"被拒、取全量通过（自校准，
  不硬编码工时）；同输入两遍构建与查询逐字段相同。
- `text/unit/planet_terrain_frame.rs`（新增 7 项）：被遮挡 tile 剔除且贴边 tile 保留
  （`culled_occlusion = 1`、`admitted = 1`、`occlusion_queries = 2`、`draws` 从 2 降到 1，
  无金字塔时对照仍是 2）；五路计数在"各剔一个"的构造输入下恒等于候选数，空集也成立；
  同输入两遍（含 stats、含 `f32::to_bits` 的选择集）逐字段相同；查询预算减一被拒且
  账本三元组不变；相机不匹配被拒；被遮挡邻居仍向细侧要 morph band（`RequireResidency`
  → `NeedResidency` 且 `missing_bands` 恰为 `(fine, East)`；切 `DropUnmorphedTiles`
  → `Degraded`、`dropped_tiles == [fine]`、0 缺失、单 pass）。

真实数字（`CARGO_TARGET_DIR=/private/tmp/prism-t-hzb`，debug info/incremental 关闭，
jobs=2）：`cargo test -p prism_world_gpu --features planet_terrain_rhi --offline` 为
lib **249 passed / 0 failed**（其中 20 项为本切片新增，既有 229 项不变）、19 个测试
目标全绿、合计 339 passed / 0 failed；`cargo fmt -p prism_world_gpu -- --check` 通过；
`cargo clippy -p prism_world_gpu --features planet_terrain_rhi --all-targets --no-deps
--offline -- -D warnings` 下本切片文件零告警（其余为本写集之外既有告警，见下）。

## 决策记录

1. **遮挡体是"地表以下的岩石"而不是"高度场包围盒"**：包围盒顶面是最高峰，穿过它不代表
   被挡，按盒剔除会误杀山谷里的可见瓦片；欠近似是唯一能由高度场诚实给出的方向。
2. **判定用"入口距离上界"而不是支撑函数**：`g(v)` 在方向锥上凸且零次齐次，
   `max_i g(p_i)` 直接就是入口距离的上界乘以 `1/forward_cosine`，比包围球/支撑函数紧，
   且仍然只依赖 4 条角射线。
3. **每级独立栅格化**：从上一级聚合会把粗 cell 的上界摊到所有子 cell，等于假设更粗的
   方向代表更细的方向，保守性会在链路里被放宽。
4. **查询从细到粗**：同级内更细的 cell 有更紧的上界，先测更可能命中，且更细的 cell
   一旦包含 cap 就更安全。
5. **两个入口而不是给 `PlanetTerrainFramePlanInput` 加字段**：该结构是 `pub` 字面量，
   加字段会破坏既有构造点（含不在本写集内的集成测试），而"传 `None` 等价于原行为"
   让所有既有调用方零改动。
6. **预算不足就拒，不返回部分金字塔/部分帧**：部分结果会让"这一帧画了什么"依赖预算的
   偶然值，且需要第二套优先级策略。
