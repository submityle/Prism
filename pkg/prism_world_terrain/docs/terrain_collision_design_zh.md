# 地形碰撞导出层设计（`terrain_collision`）

本文件对应 `pkg/prism_world_terrain/src/terrain_collision.rs` 与
`pkg/prism_world_terrain/text/unit/terrain_collision_tests.rs`。
目标只有一个：让已经建好、已经缝合好的渲染 `RegionSurface` 变成物理侧**可以直接消费**
的碰撞几何——一个封闭的三角网格（或一个高度场 patch）——并且保证**碰撞几何就是渲染
几何**：接缝处不是"重算一遍之类"的近似，而是同一个顶点的同一位模式。

---

## §0 真实缺口（先证伪"已经能导出"）

| 已有物 | 它到底负责什么 | 它不负责什么 |
| --- | --- | --- |
| `terrain_representation_transition.rs` `RegionSurface` | 承载 `tile` / 表示 / `positions` / `normals` / `indices` + 可选边界行 | 只是**渲染侧**的载体，没有物理消费形态：一个 region 一条边一套网格，接缝处两侧各有一份重合采样 |
| `face_seam.rs` `weld_face_seam` | 跨 face 棱把两侧行池化成一份顶点，**不发三角形** | 输出是"池 + 两张索引表"，不是碰撞网格；调用方还得自己把池拼进流里 |
| `dc_lod_multilevel.rs` `DcMultiLevelTransition` | 跨 LOD 生成 d 层阶梯带，自带池与三角形 | 同上，是"带"而不是"整块网格" |
| `surface_query.rs` `SurfaceQuery` | 在**一个** `RegionSurface` 上做射线/高度/最近点 | 单 surface、单表示，接缝对面的那半个世界不在它的候选里 |
| `prism_world_physics_bridge` | 物理侧当前消费的是体素化的地形近似（本轮按写集不触碰） | 只能近似地表：地形表面是等值面，体素化在薄壁/陡坡/缝隙处必然糊掉 |

所以缺口不是"少一个拼数组的循环"，而是三件事同时缺：**接缝复用**（不能重算，重算就
可能与渲染侧不一致）、**整批原子性 + 预算**（物理不能拿到半个网格）、**等价性证据**
（"碰撞 == 渲染"必须是可执行断言，而不是注释里的承诺）。

---

## §1 契约

```rust
pub fn export_collision(
    surfaces: &[RegionSurface],
    seams: &[CollisionSeam<'_>],
    format: CollisionFormat,
    limits: CollisionExportLimits,
) -> Result<TerrainCollision, TerrainCollisionError>;
```

一次调用 = 一个批次 = 一次全有或全无。没有 builder、没有中间可观察状态，所以"失败留下
半个网格"在类型层面就不可能发生。

- `CollisionSeam::Shared { source, neighbor, weld }`：跨 face 棱、两侧 LOD 相等或一侧更细，
  复用 `weld_face_seam` 的池（**只**追加池顶点，不追加三角形，因为焊接本身不发三角形）。
- `CollisionSeam::Band { source, neighbor, transition }`：跨 LOD，复用
  `DcMultiLevelTransition` 的整条阶梯（池 + 三角形逐字拷入）。
- `source` / `neighbor` 是 `surfaces` 里的槽位下标；`source` 必须与构造该 stitch 时传入的
  owner 一致。
- `CollisionFormat::TriangleSoup`：任意批次 → 索引三角形。
- `CollisionFormat::HeightfieldPatch`：恰好一个 heightfield surface → `origin` / `spacing` /
  `segments` / `heights`；DC 没有格点可描述，必须走 soup（`RepresentationMix`）。

批次形状规则（fail-closed，不是尽力而为）：

| 输入 | 结果 |
| --- | --- |
| 单 surface，无 seam | 合法，等于渲染网格逐位拷贝 |
| ≥2 surface，每条都被 seam 覆盖 | 合法 |
| ≥2 surface，有 surface 没进任何 seam | `UnstitchedBatch`（有洞的碰撞网格比没有更糟） |
| 同批次 heightfield 与 DC 混用 | `RepresentationMix` |
| 同批次 DC 与 DC 只有一条 seam | 合法（soup），两者的行都必须存在 |
| heightfield 缺边界行 | `MissingBoundaryRow` |

---

## §2 接缝复用：唯一的一份顶点

导出**没有**自己的缝合算法。它做的是把已发货的池"接进"流里，然后用逐位相等把它钉住：

1. 每侧从 `surface.boundary_row()` 取行（不是重新推：行的存在就是渲染侧当初缝合的输入）。
2. 把行的每个采样映射到该侧网格里的顶点下标：
   - heightfield 侧用**结构**定位（`edge_offsets(edge, side)`，行采样 i 对应格点索引），
     再逐位校验 `positions[that] == row.vertices()[i].position`；
   - DC 侧没有结构可依（DC 顶点不在格点上），用**位置位模式**在整块网格里找，要求
     恰好命中一个（0 个 `SeamVertexMissing`，多个 `SeamVertexAmbiguous`）。
3. 校验池：`weld.positions()` / `transition.positions()` 的每个位置必须与它对应的行采样
   **逐位相等**，否则 `SeamMismatch`。这一步是"复用"的证书——池若不是这些点，就不是
   同一份几何。
4. 追加池（`Shared` 追加 `positions/normals` + `weld.patch_indices()`；`Band` 追加
   `transition.positions()/normals()/indices()`，索引整体偏移）。
5. **重指向**：两侧行顶点在新流里的下标改成池顶点下标，然后按"旧下标升序"做一次顶点
   压缩，把不再被引用的旧行顶点丢掉。

第 5 步是整层的关键：碰撞网格里一个接缝点**只有一个**顶点，渲染网格里有两个（每侧一份）。
两者因此逐三角逐顶点不同——只在"这份重合"上不同。等价性断言的形式是
"渲染侧每个非接缝顶点逐位出现一次，接缝点两侧都映射到同一个池顶点"，见 §5。

---

## §3 量化口径

**不做量化。** 位置是渲染 `f32` 的逐位拷贝，单位是米，坐标不取整、不缩放、不偏移。
因此

- `exported.positions()[i] == surface.positions()[j]` 用 `to_bits` 比较，零容差；
- 表示精度就是 `f32` 本身：约 `6.0e-8 × |坐标|`，100 m 处约 6 µm；
- 导出**从不发明坐标**：接缝顶点来自池，其余来自渲染 surface。

高度场 patch 同理：`origin` / `spacing` 由 `positions` 的真值反推（与
`SurfaceQuery` 的 `HeightfieldLattice::derive` 同一套判据：`(2^lod+1)^2` 采样、
两轴间距为正、每个采样满足相对 `2^-20` 的均匀性），高度取格点的 `y` 位模式。

---

## §4 物理侧接口与语义对齐

| 接口 | 语义 |
| --- | --- |
| `collision_triangles(range) -> &[[u32; 3]]` | 一个 `CollisionRange` 的三角形切片；`range_of_triangle(i)` 反向定位 |
| `collision_raycast(&SurfaceRay, t_max) -> Option<CollisionRayHit>` | 与 `SurfaceQuery::raycast` 同一条射线类型、同一套 Möller–Trumbore 与同一套排序 |
| `collision_height_at([f64; 2]) -> CollisionHeightSample` | patch 走整数格插值；soup 走竖直向下射线（与 `SurfaceQuery` 对 DC 的处理一致） |

排序规则逐字沿用 `surface_query`：命中按 `(floor(t / bucket), 全局三角形下标)` 取最小，
`bucket = 2^-40 × 包围盒对角线`。单 surface 导出的三角形序号与渲染侧相同（拷贝保持顺序），
所以"同一射线命中同一三角形"是可以直接断言的，不需要解释差异。

多 surface 批次里序号不再相同（池插入流中），此时断言的是**几何**：命中三角形的三个顶点
位置与渲染侧命中三角形的三个顶点位置逐位相等。

---

## §5 预算、fail-closed、确定性

预算四项，全部在**追加之前**对**峰值预留**做 checked 准入（不是事后检查）：

- `max_vertices` / `max_triangles`：峰值含尚未压缩掉的重合行顶点；
- `max_bytes`：`24·V + 12·T`，patch 再加 `4·V`；
- `max_work_units`：拷贝与重指向的工作量。

`max_abs_coordinate` 逐坐标检查（NaN/Inf 也在这里被拒）。任一超限即返回对应错误，
`TerrainCollision` 根本不构造——不存在部分结果。

确定性：输出顺序完全由输入顺序决定（surface 槽位序 → seam 列表序 → 升序压缩），无
`HashMap`、无浮点排序、无并行。同输入两遍导出的 `positions`/`normals`/`indices`/
`stats`（含 `max_seam_gap.to_bits()`）逐位相同。

---

## §6 可执行证据（真实数字）

测试文件 `pkg/prism_world_terrain/text/unit/terrain_collision_tests.rs`，20 项，全部在
`--features mesh` 与 `--no-default-features` 两种配置下运行。

| 断言 | 实测 |
| --- | --- |
| 单 tile 往返（`to_bits` 逐顶点、逐三角） | LOD 3 球面格点 81 顶点 / 128 三角，导出与 `RegionSurface` 全等；`range` 恰好覆盖每个三角形一次 |
| patch 往返 | 同一 surface 的 `origin/spacing/segments/heights` 与格点逐位相等 |
| 跨 face（LOD 3，`weld_face_seam`） | 153 顶点 = 81 + 81 + 9 − 2×9，256 三角 = 128 + 128；`max_seam_gap == 0.0`；两侧 9 个行采样映射到同一池顶点（逐位）；`compacted_vertices == 18`；池 = 9 个重合点 |
| 跨 LOD（coarse 2 / fine 3，`DcMultiLevelTransition`） | 106 顶点 = 25 + 81 + 14 − (5 + 9)，172 三角 = 32 + 128 + 12；阶梯三角与 `transition.positions()/indices()` 逐位一致；每条 rail 边被恰好两个三角形走过、无顶点落在 rail 边内部（无 T 形接点） |
| `collision_raycast` vs `SurfaceQuery::raycast` | 7 条射线（5 命中、2 不命中，含"正打格点"与"从下方打"）：命中/不命中的判定一致，命中侧的 `triangle` / `t` / 重心 / 插值法线 / 几何法线全部 `to_bits` 相等 |
| `collision_height_at` vs `SurfaceQuery::height_at`（patch） | 7 个采样点的 `height` / `position` / `geometric_normal` / 所在 cell 与上半格判定全部 `to_bits` 相等；格点外查询被拒 |
| `collision_height_at`（soup） | 3 个采样点与 `SurfaceQuery` 的差 `<= 1.0e-3`（一个 cell 的矢高上界），且 `source` 报出命中的三角形 |
| 预算各减一 | 顶点/三角/字节/work 四项各收紧一档全部被拒，且无部分结果 |
| 混用表示 / 未缝合批次 / 池与行不匹配 | 分别 `RepresentationMix` / `UnstitchedBatch` / `SeamMismatch` |
| 两遍导出 | `positions/normals/indices/stats` 逐位相同 |

---

## §7 未完成边界（PLANNED）

- **一条棱一条 seam**：一个 surface 只有一条边界行，所以一个 surface 至多参与一次缝合；
  四棱相邻的 region 需要四次"两两批次"或未来把多条行一起给出。
- **不生成表示内部几何**：DC 的 cell 合并、洞穴/悬垂的碰撞体仍在各自 extractor。
- **不做凸分解/碰撞体简化**：输出是原始三角 soup，宽相位与形状烘焙在物理侧。
- **不接 `prism_world_physics_bridge`**（本轮显式避开跨 crate 写入），也不接
  `prism_render_scene`。
- **没有真实物理求解器验收**：等价性是几何层面的，接触稳定性/穿透量/帧时未测。
- 非 2 幂 LOD 比、`|ΔLOD| > 8` 的阶梯由 `dc_lod_multilevel` 的既有上限决定，本层不扩。
