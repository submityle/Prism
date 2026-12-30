# Cube-Sphere 跨 face 几何缝合（格点对齐 / 三角带接线 / 法线·UV 连续）设计

- 版本：Prism 0.1.0
- 适用引擎：Prism `pkg/prism_world_terrain`（engine-neutral，`no_std + alloc`，CPU）
- 状态：SHIPPED（跨 face 采样映射、格点对齐、ΔLOD ∈ {0,1} 三角带缝合、法线角平分与 UV 无缝、三角点/极点/绕序/ΔLOD≥2/四项预算的显式处理）；PLANNED（ΔLOD ≥ 2 走已发货 `dc_lod_multilevel` 阶梯、GPU 侧接线、跨 face dual-contouring cell 分解）
- 代码：`src/face_geometry_seam.rs`（1364 行）+ `src/face_seam.rs` 新增 `FaceSeamWeld::assemble`（`pub(crate)`，用于复用已发货池/索引接线）；测试：`text/unit/face_geometry_seam_tests.rs`（1224 行，19 项）
- 依赖：只读复用 `src/face_seam.rs`（`FaceSeamRow` / `FaceSeamNeighbor` / `SeamParam` / `FaceSeamLimits` / `FaceSeamStats` / `FaceSeamWeld` / `weld_face_seam` / `bridge_face_seam`）、`src/tile.rs` 的 `TileEdge`、`src/cube_sphere.rs` 的 `CubeFace` / `FaceUv` / `face_uv_to_direction`、`src/dc_lod_transition.rs` 的 `DcFaceParam`；**不修改其公开签名与语义**

## 1. 范围

`face_seam.rs` 已把跨 face 的问题解决到「棱配对 + 定点参数变换 + 顶点焊接」这一层：同一条 cube 棱上的同一个球面点，两侧能拿到**同一个顶点索引**（`weld_face_seam`）或一条按已发货阶梯补出来的桥带（`bridge_face_seam`）。它没有回答的是：

1. 给定两侧 face 的 tile 与 `FaceSeamNeighbor`，怎样把一侧的**格点位置**映射到另一侧的参数域，并可逆、逐位相同；
2. 两侧 LOD 相同但格点不重合、或两侧 LOD 相差 1 时，带怎么接、三角形怎么发、每格几个三角；
3. 交界顶点的法线为什么是**两侧曲面法线的角平分线**，UV 为什么能跨 face 无插值误差。

本切片交付这三件事，并给出可执行证据。

**不含**（有意留给后续切片）：ΔLOD ≥ 2 的缝合（本切片显式拒绝，指向 `dc_lod_multilevel`）、GPU 侧接线与 vertex morph、跨 face 的 dual-contouring cell 分解、渲染帧的时/画质验收。

## 2. 与既有模块的分工

| 模块 | 负责 | 本切片的关系 |
|---|---|---|
| `face_seam.rs` | 24 条有向棱的配对、`SeamParam` 定点变换、顶点焊接、桥带 | **复用**：配对表、`SeamParam`、`FaceSeamWeld` 接线契约；不复制任何棱表 |
| `face_seam_normal_band.rs` | 接缝两侧各 N 圈内的法线平滑带 | **不重叠**：它平滑的是「已经焊好的接缝两侧」的顶点法线，本切片只决定交界顶点本身的那一个法线 |
| `dc_lod_transition.rs` | 同一参数域内 2:1 接缝 | 不重叠（同域）；`DcFaceParam` 被本切片当作格点类型复用 |
| `dc_lod_multilevel.rs` | 同一参数域内 \|ΔLOD\| ≤ 8 的阶梯 | 不重叠；ΔLOD ≥ 2 的跨 face 情形**显式拒绝**并指向它 |
| `tile.rs` / `cube_sphere.rs` | tile 拓扑、face→球的映射 | 只读复用：面棱方向、球面方向函数 |

## 3. 契约与不变量

### 3.1 两侧样本的寻址

一行的第 `k` 个样本位置由 `seam_lattice(edge, along, ring, segments)` 给出（`along` 沿棱、`ring=0` 就是棱本身、`ring>0` 朝面内）：

| 棱 | 面内坐标 `(u, v)` |
|---|---|
| West | `(ring, along)` |
| East | `(segments - ring, along)` |
| South | `(along, ring)` |
| North | `(along, segments - ring)` |

`ring = 0` 时与已发货 `FaceEdge::param(index, segments)` 逐位一致（有测试逐条棱、逐 LOD 断言）。`ring` 正向朝面内，所以两侧的 `ring` 在缝上彼此指向对方——这正是「同一物理距离在两侧拿到同一个 ring 数值」的前提。

### 3.2 沿棱映射 `map_along`

`SeamAlignment::map_along(along)` = `SeamParam::from_lattice` → `FaceSeamNeighbor::map_param` → `SeamParam::to_lattice`，与已发货 `map_lattice` 同式。性质（全部有测试）：

- **精确**：全程整数定点（30 位小数），不出现 `f32`，不四舍五入；非格点直接 `ParamNotRepresentable` 而不是就近取整；
- **对合**：`map_along_back(map_along(a)) == a`，逐位；
- **两跳等于一跳**：与 `FaceSeamNeighbor::map_lattice` 逐项相同（24 条棱 × LOD 0..=3 × Δ ∈ {0,1}）；
- 两侧格点不等时只在**共享（较粗）格点**上可表示，其余报错。

### 3.3 缝坐标 `SeamAtlasUv`

`atlas_uv(side, along, ring)` 给出一个**跨 face 唯一**的缝坐标：`u` 是棱方向的 30 位定点参数（两侧同一个 `u32`，因为它是先归一化到 canonical 侧再原样交给两侧），`v` 是带符号的跨缝距离（source 为负、neighbor 为正、缝上恰为 `0`），量纲用各自 `segments` 的 `step = ONE / segments`——于是 LOD 差 1 时「等物理距离」拿到**等 raw 值**，纹素密度跨 face 不变。`v` 的绝对值两侧逐位相等，符号相反，测试断言。

## 4. 跨 face 采样映射与可逆性

`SeamAlignment` 是这条能力的唯一入口：

```rust
SeamAlignment::from_edges(link, source_edge, source_segments, neighbor_segments)
SeamAlignment::new(source_row, neighbor_row, link)
```

neighbor 边**不由调用方给**，而是由已发货 `face_seam_neighbor(source)` 推导（`SeamLink::FaceInterior` 时等于 source），`new` 再校验调用方的行确实落在推导出的边上——这样两张表（tile 与 face_seam）不可能被调用方配错。

- `SeamLink::CubeEdge`：跨 face，走 24 条有向棱的配对（含转置与镜像）；
- `SeamLink::FaceInterior`：同一 face 内两个 tile 共享的内部棱，`along` 恒等。

两条路径共用同一套 `direction` / `param` / `atlas_uv` 代码，因此「同 face 邻接」与「跨 face 邻接」的差别只有配对是否为恒等。测试用**同一份格点输入**分别走两条路径，断言跨 face 版本与「把第二个 face 展开到同一参数域」的参照结果在球面点上 `f32 ==`（不是 `to_bits`，因为 `-u` 会造 `-0.0`）。

## 5. 缝合接线约定与闭式

`stitch_face_seam(source, neighbor, link, limits) -> FaceSeamWeld` 复用已发货接线：

- **顶点池**：`source 行 ++ neighbor 行`，两侧**不合并**（两条线本就不同，合并就等于抹掉裂缝）→ 池大小 `2^s + 2^n + 2`；
- **索引图**：`source_to_welded` 恒等、`neighbor_to_welded` 偏移 source 行长度；
- **共享格点**：`2^min(s,n) + 1` 个，每个在池里两个顶点，但**法线写成同一个值**（角平分线），UV 写成同一个值；
- **三角形**：

| 情形 | 共享格数 | 每格 | 闭式 |
|---|---|---|---|
| ΔLOD = 0 | `2^lod` | 2 | `2 · 2^lod`，索引 `[a,b,d, a,d,c]` |
| ΔLOD = 1 | `2^min` | 3 | `3 · 2^min`，粗格五边形从细侧中点扇形 `[f1,f0,g0, f1,g0,g1, f1,g1,f2]`（粗侧在 neighbor 时整体反向发射） |

闭式由 `seam_band_vertices` / `seam_band_triangles` / `seam_band_triangles_per_cell` / `seam_band_shared_vertices` 公开，`stats()` 逐项回报同值，测试两侧都断言。

三角点（`stitch_face_corner`）：三个 face 各给一行，角点由**几何**推导（每行两端共 `[0,1]^3` 个组合中恰好一组三点 `f32 ==`），不是由调用方指名；角点法线是三次顺序角平分（对三个输入对称）；`side_maps` 让三侧都指向**同一个池顶点**，池大小 `len0+len1+len2-2`。

## 6. 法线 / UV 连续性

### 6.1 法线

交界顶点法线 = 两侧曲面法线的**单位角平分线**（复用 `face_seam.rs` 的既有约定），并写进**两侧两个池顶点**，所以缝合后同一个球面点在两个 face 上拿到逐位相同的法线（测试断言 `== 0.0` 夹角）。两侧原始法线的夹角受 `limits.min_normal_cos` 约束，超限报 `NormalMismatch`。

### 6.2 UV

`atlas_uv` 的 `u` 是同一个 `u32` 派生一次给两侧，`v` 的绝对值逐位相等、符号相反。因此沿棱取 `2^lod + 1` 个点，两侧 UV 的差**不是「小于 1e-6」而是精确 0**：测试同时断言 `< 1e-6` 与 `== 0.0`（逐位）。

## 7. 退化与边界情形

| 情形 | 行为 | 证据 |
|---|---|---|
| 极点（`±Y` 轴上的样本） | `PoleOnSeam` 拒绝：极点落在 face 中心，不可能在棱上 | `pole_samples_are_refused_and_real_seams_never_hit_one`（同时断言 24 条真实棱的采样永不为极点） |
| face 角点（3 face 交汇） | `stitch_face_corner`，三侧都参与、角点只出现一次、池恰好覆盖 | `a_cube_corner_merges_into_one_vertex` |
| 绕序不一致（行被倒序 / 样本被重排） | `WindingMismatch`：每个样本必须落在自己棱方向的 `dot ≥ 0.999999` 上 | `a_reversed_neighbor_row_is_a_winding_conflict` |
| 两侧行配错（缝宽异常） | `SeamGapExceedsLimit`：配对样本距离必须 ≤ `max_seam_gap` | 上述 + `mismatched_rows_are_refused` |
| 两侧法线反向 | `NormalMismatch`（`cos < min_normal_cos`）。`DegenerateNormal` 只是防御分支，不可达 | `inverted_neighbor_normals_are_a_normal_mismatch` |
| 两行完全重合 | `DegenerateTriangle`，并提示那是一个 `weld`，不是带 | `coincident_rows_are_a_weld_not_a_band` |
| LOD 差 ≥ 2 | `LodDeltaNotAdjacent`（指向 `dc_lod_multilevel` 阶梯） | `a_lod_gap_of_two_needs_the_ladder` |
| 棱/行不匹配、非 2 幂格点、越界 | `FaceEdgeMismatch` / `LatticeNotPowerOfTwo` / `LatticeOutOfRange` | 同上 |

## 8. 四项预算（fail-closed）

| 预算 | 闭式 | 减一 |
|---|---|---|
| `max_vertices` | `2^s + 2^n + 2` | `VertexLimit` |
| `max_triangles` | `2·2^min` 或 `3·2^min` | `TriangleLimit` |
| `max_work_units` | `pool·8 + shared·8 + triangles·4` | `WorkLimit` |
| `max_bytes` | `pool·24 + pool·8 + index_count·4` | `ByteLimit` |

四项都在**第一次分配之前**比较（`stitch_face_seam` 里先算闭式、再 `try_reserve`），因此被拒的调用不留下任何缓冲区；`try_reserve` 失败另报 `AllocationFailed`。`FaceSeamLimits` 自身非法（NaN / 负值 / 非 2 幂）先报 `LimitsInvalid`，与预算同属准入检查。测试对四项各减一断言被拒，并对 `LimitsInvalid` 单独断言「在任何工作之前拒绝」。

## 9. 可执行证明

19 项测试（`text/unit/face_geometry_seam_tests.rs`），典型覆盖 6 face × 4 棱 × LOD 0..=3 × Δ∈{0,1} × 粗侧两种：

| 主题 | 测试 |
|---|---|
| 采样 / 可逆 | `seam_lattice_reproduces_the_shipped_edge_param`、`map_along_is_exact_and_involutive`、`cross_face_resampling_is_the_unfolded_reference` |
| 同 face vs 跨 face 逐位一致 | `a_cross_face_stitch_equals_the_unfolded_stitch`、`an_interior_link_is_the_identity_frame` |
| 格点对齐 / 闭式 | `equal_lod_band_matches_the_closed_form`、`lod_gap_one_band_matches_the_closed_form` |
| 法线 | `seam_normals_are_the_unit_bisector_on_both_sides`、`cross_face_normals_agree_across_the_seam` |
| UV | `atlas_uv_is_seamless_across_the_faces` |
| 角点 | `a_cube_corner_merges_into_one_vertex` |
| 退化 | `pole_samples_are_refused_and_real_seams_never_hit_one`、`a_reversed_neighbor_row_is_a_winding_conflict`、`inverted_neighbor_normals_are_a_normal_mismatch`、`coincident_rows_are_a_weld_not_a_band`、`a_lod_gap_of_two_needs_the_ladder`、`mismatched_rows_are_refused` |
| 预算 | `budgets_fail_closed_one_unit_early`、`an_invalid_budget_is_refused_before_any_work` |

### 实测数字

- 跨 face 输入法线夹角：**实测最大 0.0 rad**（两侧同一球面点，法线只差 `f32` 舍入；断言 `< 1e-4` 且 `== 0.0`）；
- 缝合后交界法线两侧夹角：**实测 0.0 rad**（逐位相同，断言 `== 0.0`）；
- 沿棱 UV 差：**实测 0.0**（`u` 逐位相同、缝上 `v` 两侧均为 0；断言 `< 1e-6` 且 `== 0.0`）；
- 缝外等物理距离：两侧 `v` 的绝对值逐位相等、符号相反（ΔLOD=1 时 source `ring=1` ↔ neighbor `ring=2`）；
- 角点：lod=2（`segments=4`）三行 pool = `3·5-2 = 13`，角点 `(1,1,1)/√3` 在池中只出现一次。

## 10. 八维评估

1. **正确性**：闭式与 `stats()` 互相校验；格点映射与已发货 `map_lattice` 交叉校验；同 face / 跨 face 两条路径逐位比对。
2. **精确性**：全程整数定点，唯一 `f32` 是位置/法线本身；凡「相等」的判据都用 `==` 而非 eps，只有 `min_normal_cos` / `max_seam_gap` / 方向界 0.999999 是准入阈值。
3. **可逆性**：`map_along` 对合、`SeamParam` 往返逐位。
4. **健壮性**：22 个错误变体，全部 fail-closed；`DegenerateNormal` 标注为不可达的防御分支。
5. **可组合性**：输出直接是 `FaceSeamWeld`（池 + 两张索引图 + 三角），可替换 `bridge_face_seam` 接入同一条 draw stream。
6. **可观测性**：`FaceSeamStats` 逐项回报闭式量（含 `max_seam_gap`、`work_units`、`peak_bytes`）。
7. **可测性**：19 项测试覆盖采样、对齐、接线、法线、UV、退化、预算。
8. **局限**：ΔLOD ≥ 2 未实现（显式拒绝）；`stitch_face_seam` 假定两行是同一缝的两侧（由 `check_row_order` 与 `max_seam_gap` 强制），不适用于把两条不相邻的线硬接。

## 11. 未覆盖 / 后续

- ΔLOD ≥ 2 的跨 face 缝合：应复用 `dc_lod_multilevel` 的嵌套阶梯，本切片只做显式拒绝；
- 极区高 LOD 的 tile 在棱上的实际采样密度提高（本切片只保证棱本身与极点拒绝）；
- GPU 侧：`bridge_face_seam` 与本函数的选路策略、vertex morph、以及接缝的实际帧时/画质验收。

## 12. 验证记录

- `cargo test -p prism_world_terrain --features mesh --offline` → **312 passed; 0 failed**（基线 293 + 本切片 19）
- `cargo test -p prism_world_terrain --offline`（默认 feature）→ **308 passed; 0 failed**（基线 289 + 本切片 19）
- `cargo fmt -p prism_world_terrain -- --check` → 无输出（clean）
- `cargo clippy -p prism_world_terrain --features mesh --all-targets --no-deps --offline -- -D warnings` → 12 处告警，**全部在既有文件**：`dual_contouring.rs` 4、`bake.rs` 4、`planet_publication.rs` 3、`planet_mesh.rs` 1；本切片文件（`face_geometry_seam.rs`、`face_geometry_seam_tests.rs`、`face_seam.rs` 的 `assemble`、`lib.rs` 的接线）**零告警**。按任务要求如实列出、不修既有告警。
