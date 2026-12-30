# 地形表面查询层设计（`surface_query`）

本文件对应 `pkg/prism_world_terrain/src/surface_query.rs` 与
`pkg/prism_world_terrain/text/unit/surface_query_tests.rs`。
目标只有一个：让已经建好的一个地形 region（heightfield **或** Dual Contouring）
能回答物理、相机、放置、视线判定都要问的三个问题——**这条射线打到什么**、
**这个 XZ 上方地表多高**、**离我最近的表面点在哪**——并且答案确定、定点友好、
失败时什么都不留下。

---

## §0 真实缺口（先证伪「已经能查」）

| 已有物 | 它到底负责什么 | 它不负责什么 |
| --- | --- | --- |
| `heightfield_surface.rs` `PlanarHeightfieldSurface::sample_xz_mm` | 一个**已烘焙平面 tile** 的 `i128` 纯整数高度采样，半开覆盖、`O(1)` | 只认平面 embedding 的毫米格，不认 `RegionSurface`、不认 DC、不做射线/最近点、不返回法线与表示 |
| `terrain_representation_transition.rs` `RegionSurface` | 承载 `positions/normals/indices` + 表示 + 边界行，并在构造期校验流 | **零查询**：拿到几何不会读它 |
| `dual_contouring.rs` `DualContouringMesh` | 提取等值面并给出 `positions/normals/indices/stats` | 同上，纯生产者 |
| `tile.rs` `TileKey::bounds` | tile 的世界 AABB | 不含任何几何 |
| `dc_lod_*` / `face_seam*` | 接缝拓扑与法线 | 不碰「射线/高度/最近点」 |

`docs/prism_world_system_implementation_zh.md` 的 M6 未完成清单一直写着「physics /
相机 / 放置 / 视线判定」没有消费者入口。`RegionSurface` 已经能把两种表示放在同一个
结构里，但**谁都可以拿到几何、谁都不能问它问题**——这就是本层的缺口。它不是「少一个
求交公式」（求交是十行代码），而是缺**统一入口 + 确定性规则 + 可执行的加速证据 + fail-closed**。

---

## §1 契约

### §1.1 一个入口，两条内部路径

`SurfaceQuery::new(&RegionSurface, SurfaceQueryLimits)` 借用 surface、按
`RegionSurface::representation()` 分派，只做一次校验并建一次加速结构：

| 查询 | heightfield 内部路径 | Dual Contouring 内部路径 |
| --- | --- | --- |
| `raycast(&SurfaceRay, t_max)` | 均匀网格（dims = `[segments, 1, segments]`）+ 3D DDA | 立方均匀网格（`cube_resolution`，≤ 64³）+ 3D DDA |
| `height_at([x, z])` | **格点定位 + 手写双线性/三角插值，不遍历三角形** | 从 `bounds.max[1] + cell` 向下的 `raycast`，多值面取最上命中 |
| `closest_point([x, y, z])` | 同上网格 + 半径盒扫描 | 同上网格 + 半径盒扫描 |

三个入口的返回类型都带 `tile()` 与 `representation()`，因为下游（物理/相机）必须知道
命中属于哪个瓦、哪种表示。`SurfaceRayHit` 另带 `t`、重心坐标、插值法线、几何法线；
`SurfaceHeightSample` 带 `height`/`normal`/`geometric_normal`/`source`
（`Lattice { cell, upper }` 或 `Triangle { triangle }`）；`SurfaceClosestPoint` 带点、
距离与法线。

`height_at` 的 heightfield 分支**不读索引表**：给定 `RegionSurface` 的格点序是
`z * side + x`、`side = 2^lod + 1`，本层从 `positions` 自己推导 `HeightfieldLattice
{ segments, side, origin, spacing }`（要求 `positions.len() == side²`、`spacing` 两轴
各自均匀且相对误差 ≤ `LATTICE_UNIFORMITY_RELATIVE = 2^-20`，否则 `NotAUniformLattice`），
然后 `u = (x - origin.x) / spacing.x`、`v = (z - origin.z) / spacing.z`，夹进
`[0, segments]`，取整得格、余量 `fx/fz`，用 `fx + fz <= 1` 选 a-c-b 或 b-c-d 三角。
最坏读 3 个（下三角）或 4 个（上三角）角点。

### §1.2 为什么 heightfield 的 `height_at` 必须 O(1) 且可证明

`SurfaceQueryWork` 是这条契约的可执行形式：`cells_visited`、`triangles_tested`、
`corner_reads`。heightfield `height_at` 恒返回
`{ cells_visited: 0, triangles_tested: 0, corner_reads: 3 | 4 }`——**与格点规模无关**。
测试在 `level 3`（8×8 格）与 `level 6`（64×64 格，4096 格 / 8192 三角）上各采样 64 次，
断言 `triangles_tested == 0` 且 `corner_reads <= 4`，两次的计数分布逐项相同。
另一条测试直接比对**三角表被换序**的同一格点高度（`heightfield_with_table(.., true)`）
逐位相等，证明这条路真的没读三角形。

### §1.3 线性 oracle 不是摆设

`raycast_linear` / `raycast_linear_counted` / `closest_point_linear` 是与加速版
**同一套算术、同一套排序**、只是不做空间剔除的参考实现。契约是：两者**逐位相同**。
这条比「结果差不多」强得多——它把「加速结构有没有丢候选」变成可断言的命题，
并且顺带证明遍历顺序不进入结果（否则浮点求和顺序会让位不同）。
测试用 LCG 扫 128 条射线（含斜穿、贴身、越界）与 48 个查询点，逐位比较
`t().to_bits()`、`barycentric()`、`triangle()`、`point().map(f64::to_bits)`。

---

## §2 确定性

### §2.1 逐位可复现的来源

本层不遍历 `HashMap`、不按时钟/地址/随机数排序、不做并行归约；网格按 `(x, y, z)`
线性序构造，候选按显式全序比较。于是「同输入两次逐位相同」是结构性事实。
测试 `query_is_bit_stable_across_rebuilds` 独立构造两次 `SurfaceQuery`（两次
`Acceleration::build`、两次分配），对同一个射线/高度/最近点逐位比较。

### §2.2 边与顶点退化：包含式判定 + 索引全序

射线恰好穿过两个三角形的**公共边**、或恰好穿过**顶点**时，浮点边函数可能一侧
算出 `-1e-17`、一侧算出 `+2e-17`。规则有两条，缺一不可：

1. **包含式接受**：边函数只要求 `e >= -slack`，其中
   `slack = RAY_EDGE_SLACK_ULPS(4) * f64::EPSILON * (|p| + |q|)`——正好是两个乘积
   自身的舍入误差上界。因此**两侧都会接受**这个命中，不会因为最后一位而丢面。
2. **索引全序裁决**：多个候选同时命中时按全序
   `(floor(t / bucket), triangle_index)` 取最小，其中
   `bucket = RAY_T_BUCKET_RELATIVE(2^-40) * 网格对角线`。落在同一 bucket 的候选
   由**较小的三角形索引**获胜——这就是「索引决定」而不是「舍入决定」。
   bucket 是网格对角线的 `2^-40`，比输入 `f32` 坐标的量子小约 4 个数量级，
   因此它永远不会把两个**几何上不同**的命中并成一个。

测试 `shared_edge_and_vertex_hits_are_index_decided_and_bit_stable` 构造一条正好穿共
享边的射线与一条正好穿共享顶点的射线，各跑两遍：两遍逐位相同，且改索引顺序
（`shared_edge_soup(true)`）后胜者随之变成新的低索引面——命中没丢，胜负由索引定。

### §2.3 格线/对角线的 tie

- 位置恰好落在**内部格线**上：归**正侧**格子（`height_at` 的 `cell` 取 `floor`，
  故 `x = 3.0` 属于格 `3`，见测试 `heightfield_grid_lines_and_the_shared_diagonal_have_a_declared_cell`）。
- 位置恰好落在**共享对角线** `fx + fz == 1` 上：归 **a-c-b**（`upper = false`）。
- 位置恰好在**远端边界** `x = origin + segments * spacing` 上：合法，落在最后一格。

这三条与 `PlanarHeightfieldSurface` 已发货的规则一致，不是第二套约定。

### §2.4 误差界

输入是 `f32` 位置/法线，进入算术时无损。所有非整数结果都是 `f64`，界如下：

| 结果 | 界 | 依据 |
| --- | --- | --- |
| `height_at`（heightfield） | `HEIGHT_INTERPOLATION_ULPS(4) * eps * max|角点高度|` | 3 次乘 + 2 次加 + 1 次选择，无 transcendental |
| `raycast` 的 `t` | 与精确值相差 ≤ `bucket`（`2^-40 × 对角线`） | 剪切空间内 1 次除法 + 3 次乘加 |
| `raycast` 的 `barycentric` | 每个权重在 `[-slack, 1 + slack]` 内，和为 1（±4 ulp） | `det = e0 + e1 + e2`，`[e1, e2, e0] / det` |
| 边/顶点接受带 | `±slack`（解析舍入上界，非经验容差） | 见 §2.2 |
| `closest_point.distance` | 到三角形最近点的欧氏距离，误差 ≤ 4 ulp | Ericson 六区 + `libm::sqrt` |

`t` 的重心插值公式在本层手算并测试过：`det = e0 + e1 + e2`，
权重 `[e1, e2, e0] / det`，`t = w · Az`。

---

## §3 加速结构与真实倍数

### §3.1 结构

`Acceleration` = 一次两遍计数 + 一遍填充的**均匀网格**（不是 BVH）：
每个三角形按 AABB 落进它覆盖的所有格子（`start: Vec<u32>` 前缀和 +
`items: Vec<u32>` incidence 表），查询时 3D DDA 逐格推进。
用均匀网格而非 BVH 的理由：格点查询与 `height_at` 共用同一套坐标算术；
DDA 是整数步进、无浮点分支、遍历顺序与几何无关，正好满足 §2.1 的逐位可复现；
而 DC 的三角形尺寸在同一 region 内接近均匀（等值面提取的产物），
分层结构在 2K 三角规模上省不下遍历开销。

退化轴（平面 `y = 0` 的 soup）强制 `dims[axis] = 1`：多出来的空层只会白走。

### §3.2 实测（操作计数，非估算）

`SurfaceQueryWork` 是真实计数器（每次三角形测试自增）。fixture 与数字都来自
`raycast_acceleration_visits_a_fraction_of_the_triangles` 与
`closest_point_matches_the_linear_oracle_and_an_analytic_distance` 的真实执行：

| fixture | 三角 | 格 | incidence | 逻辑字节 | 加速 | 线性 | 倍数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `flat_soup(32, 5)`，陡直射线 | 2048 | 169 | 3872 | 114472 | 18 测试 / 1 格 | 2048 | **113.8×** |
| `wavy_soup(32, 5)`，斜穿下行射线 | 2048 | 2197 | 40886 | 270640 | 194 测试 / 8 格 | 2048 | **10.6×** |
| `wavy_soup(32, 5)`，贴合点最近点查询 | 2048 | 2197 | 40886 | 270640 | 146 测试 / 13 格 | 2048 | **14.0×** |
| heightfield level 6 `height_at` | 8192 | 4096 | — | — | `{0, 0, 3}` | — | **与 N 无关** |

逻辑字节 = 每三角 AABB（48 B）+ 每格偏移（4 B）+ 每条 incidence（4 B），由
`bytes()` 报告并被 `max_bytes` 在分配前准入。

两个倍数差 10 倍的原因写清楚：平顶 fixture 上射线的第一个格子就含命中的三角形，
DDA 走 1 格就结束；阶梯 fixture 上射线必须真的走 8 格才能到命中格，
每格又各有若干三角形——这才是接近最坏情况的真实路径，
所以「113×」是上界漂亮值，「10.6×」是可复现的常态值。

`closest_point` 的扫描半径以种子格最佳距离为界（更近的三角形必在盒内，故一次即精确），
盒体积 ≥ 网格一半时退回全平扫（更近的候选照样不会漏，因为线性版本本来就是全集）；
这条启发式把「查询点离表面很远」时 1.5× 变慢的情形挡在 1× 以内。

---

## §4 fail-closed

### §4.1 拒绝清单（分配前）

`SurfaceQuery::new` 在任何 `Vec` 分配之前按固定顺序校验；`height_at`/`raycast`/
`closest_point` 在返回前校验各自的输入。错误类型 `SurfaceQueryError` 是本模块**独立
新增**的 18 变体枚举（`Display` + `core::error::Error`），**没有扩任何既有枚举**。

| 类别 | 触发 | 变体 | 证据测试 |
| --- | --- | --- | --- |
| 空几何 | 无三角形 / 无位置 | `EmptyGeometry` | `empty_geometry_is_refused` |
| 非有限 | 位置、法线、射线分量、`t_max` 为 `NaN`/`inf` | `NonFiniteCoordinate` / `InvalidRange` | `out_of_range_and_non_finite_inputs_are_refused`、`zero_direction_and_invalid_range_are_refused` |
| 越界 | XZ 在格点范围外 / 射线下方无面 | `OutsideLattice` / `OutsideSurface` | 同上 + `dual_contouring_raycast_misses_outside_the_triangle_and_the_range` |
| 索引越界 | 索引命名不存在的顶点 | `IndexOutOfRange`（构造期） | `out_of_range_index_is_refused_before_a_query_exists` |
| 法线退化 | 零长顶点法线 / 插值法线相互抵消 | `DegenerateNormal` | `degenerate_triangle_and_normal_are_refused` |
| 退化三角形 | 零面积 | `DegenerateTriangle` | 同上 |
| 流形状 | 位置与法线长度不等 / 索引非 3 的倍数 | `AttributeMismatch` / `TriangleStreamMismatch` | `index_stream_shape_is_refused` |
| 非均匀格 | heightfield 格点不是均匀网格 | `NotAUniformLattice` | `non_uniform_lattice_is_refused` |
| 预算 | 三角/格/incidence/字节四项 | `TriangleLimit` / `CellLimit` / `CellPairLimit` / `ByteLimit` | `budgets_refuse_before_allocating`（四项各减一，逐项断言） |
| 溢出/分配 | `usize`/`u32` 装不下、分配器拒绝 | `SizeOverflow` / `AllocationFailed` | 由 `checked_*` + `try_reserve` 路径覆盖 |

`IndexOutOfRange` 的诚实说明：`RegionSurface` 的构造器（`validate_streams`）已经拒绝
越界索引，因此**一个已提交的 surface 不可能带越界索引**。查询层仍保留同一判定作为
纵深防御，测试证明的是「这类 surface 在查询层存在之前就被关掉」——这是真实的
fail-closed 证据，而不是伪造一个不可能状态。

---

## §5 证据（真实执行）

环境：`CARGO_TARGET_DIR=/private/tmp/prism-t-query`、
`CARGO_PROFILE_DEV_DEBUG=0`、`CARGO_INCREMENTAL=0`、`CARGO_BUILD_JOBS=2`、全程 `--offline`。

| 命令 | 结果 |
| --- | --- |
| `cargo test -p prism_world_terrain --features mesh --offline` | lib **263 passed / 0 failed**（基线 242 + 新增 21） |
| `cargo test -p prism_world_terrain --no-default-features --offline` | lib **259 passed / 0 failed**（基线 238 + 新增 21） |
| `cargo fmt -p prism_world_terrain -- --check` | exit 0 |
| `cargo clippy -p prism_world_terrain --features mesh --all-targets --no-deps --offline -- -D warnings` | 本模块两个文件 **0 条**；crate 级仍被 10 条既有告警阻断（`dual_contouring.rs` 4、`planet_publication.rs` 3、`bake.rs` 2、`planet_mesh.rs` 1），均在本写集之外未改 |

21 项测试与它们各自的断言对象：

| 测试 | 断言什么 |
| --- | --- |
| `heightfield_height_is_bitwise_the_hand_interpolation` | 8 个采样点（含格线、对角线、远端边界）与测试内**独立重算**的双线性/三角插值逐位相同 |
| `heightfield_height_reads_at_most_four_corners_and_never_a_triangle` | 64 次采样 `triangles_tested == 0`、`cells_visited == 0`、`corner_reads <= 4` |
| `heightfield_height_does_not_consult_the_triangle_table` | 三角表换序后高度逐位不变 |
| `heightfield_height_is_zero_work_whatever_the_lattice_size` | level 3 与 level 6（4096 格）计数分布相同 → O(1) |
| `heightfield_grid_lines_and_the_shared_diagonal_have_a_declared_cell` | 格线归正侧、对角线归 a-c-b、远端边界合法 |
| `dual_contouring_raycast_hits_an_analytic_triangle` | 两个解析例：`t == 2.0`/重心 `[0.5, 0.25, 0.25]`/位置/法线逐位；斜三角 `t == 1.0` |
| `dual_contouring_raycast_misses_outside_the_triangle_and_the_range` | 平行、反向、穿平面但出三角、超出 `t_max` 四例全 `None` |
| `shared_edge_and_vertex_hits_are_index_decided_and_bit_stable` | 穿边/穿顶点两遍逐位相同；换索引序后胜者随之改变（命中不丢） |
| `raycast_acceleration_visits_a_fraction_of_the_triangles` | `18 < 2048/8` 与 `194 < 2048/4`，且两臂结果逐位相同 |
| `accelerated_and_linear_raycast_agree_bitwise_on_a_sweep` | 128 条射线逐位相同 |
| `query_is_bit_stable_across_rebuilds` | 两个独立构造的 query 三种查询全逐位相同 |
| `closest_point_matches_the_linear_oracle_and_an_analytic_distance` | 解析距离 1.0 逐位、横扫 48 点逐位、贴合点 `146 < 2048/2` |
| `heightfield_raycast_agrees_with_height_at` | 同一 XZ 上 `raycast` 与 `height_at` 的高度在声明界内一致 |
| `empty_geometry_is_refused` | 空位置流 / 空索引流 → `EmptyGeometry` |
| `out_of_range_and_non_finite_inputs_are_refused` | XZ/射线 `NaN`/`inf`、越界 → 对应变体 |
| `degenerate_triangle_and_normal_are_refused` | 零面积 → `DegenerateTriangle`；零法线与抵消法线 → `DegenerateNormal` |
| `non_uniform_lattice_is_refused` | 间距不均匀 → `NotAUniformLattice` |
| `budgets_refuse_before_allocating` | 四项预算各减一 → 四项各自变体 |
| `index_stream_shape_is_refused` | 索引非 3 倍数、位置/法线不等长 |
| `out_of_range_index_is_refused_before_a_query_exists` | 构造期 `IndexOutOfRange`；查询层预算仍先拒 |
| `zero_direction_and_invalid_range_are_refused` | 零方向 `ZeroDirection`、负/`NaN` `t_max` `InvalidRange` |

---

## §6 未完成边界（明确不做的）

- **不生成几何**：只读 `RegionSurface`，不提取、不重采样、不修改。
- **不做坐标变换**：`height_at` 读 region 自己的局部帧（`+Y` 向上，正是
  `RegionSurface::heightfield` 与 DC 提取器产出的帧）。旋转帧下的查询由调用方投影。
  行星 cube-sphere 的毫米局部坐标没有在这里重新推导。
- **`height_at` 多值面取最上命中**：DC 的垂直查询语义是「从上方往下第一次命中」，
  洞穴/悬垂的下表面需要 `closest_point` 或多次 `raycast`，不在这里假装成单值图。
- **无浮点计时**：加速证据是**操作计数**（可复现、与机器无关），不是 wall-clock；
  本层不宣称任何帧时或吞吐。
- **不做宽相位/跨 region**：一个 `SurfaceQuery` 绑一个 `RegionSurface`；
  跨瓦剔除仍由 `tile.rs`/`StreamScheduler` 负责，本层不接。
- **不接产品**：物理 DSL、相机、放置管线、GPU 侧查询都没有接线；
  本层只是 CPU 契约层。
- **无 SIMD / 无并行**：单线程标量实现，逐位可复现优先于吞吐。

---

## §7 决策记录

1. **为什么新错误枚举而不是扩 `RepresentationTransitionError`**：任务书明确要求
   「错误类型独立（不扩既有枚举）」；且查询失败与「切换表示失败」是两种责任，
   混在一个枚举里会让 `switch_representation` 的匹配式被迫处理查询错误。
2. **为什么保留一套线性 oracle 并逐位对齐**：没有 oracle，「加速没丢命中」只能靠人读代码；
   有了它，遍历顺序无关性变成断言，且顺带证明浮点求和顺序不进入结果。
3. **为什么用均匀网格 + DDA 而不是 BVH**：见 §3.1；在这个规模上 BVH 省不下遍历开销，
   却会引入浮点比较与树序依赖，直接威胁 §2.1。
4. **为什么 bucket 取 `2^-40 × 对角线`**：要比输入 `f32` 量子小足够多（4 个数量级）
   才不会把不同命中并成一个，又要比 `f64` 的有效位数大足够多才不会被舍入抖开；
   `2^-40` 同时满足两头，且是纯 2 的幂、可精确表示。
5. **为什么 heightfield 路径不从索引表走**：`height_at` 的格点定位是整数算术，
   直接读角点可以让「不遍历三角形」变成可断言的计数（`triangles_tested == 0`）；
   走索引表会把这个断言变成「碰巧很少」。
6. **为什么 `closest_point` 在盒体积过半时退回平扫**：半径盒扫描的收益来自盒子小；
   盒子接近整个网格时走格反而比平扫贵（实测 1.5× 慢），而平扫结果与盒扫**逐位相同**
   （盒外的三角形不可能比种子最佳更近），故这是纯收益的回退，不是近似。
7. **为什么 `height_at` 对 DC 用向下射线而不是最近点**：「高度」对非图表面本来就有歧义，
   取「从上往下第一次命中」是唯一能同时满足物理贴地、相机与放置的语义，且复用同一
   `raycast`（同一套确定性规则），不引入第二套求交。
