# 地形多表示切换过渡层设计（`terrain_representation_transition`）

本文件对应 `pkg/prism_world_terrain/src/terrain_representation_transition.rs` 与
`pkg/prism_world_terrain/text/unit/terrain_representation_transition_tests.rs`。
目标只有一个：让一个地形 region 在 **heightfield 表示**与 **Dual Contouring 表示**之间
切换时，边界几何仍然水密，并且这次切换在失败时不留下任何痕迹。

---

## §0 真实缺口（先证伪「已经能切」）

| 已有物 | 它到底负责什么 | 它不负责什么 |
| --- | --- | --- |
| `representation.rs` `RepresentationSpec::estimate_work` / `RepresentationChoice` | 成本与「是否需要转换」的数据契约（`work_units`、`bytes`） | 不碰几何：没有任何顶点、边、索引 |
| `rebake.rs` | 用 `RepresentationChoice` 做 batch 成本规划 | 同上，纯预算 |
| `face_seam.rs` `weld_face_seam` / `bridge_face_seam` | 同一条 cube 棱上**两条 `FaceSeamRow`** 的焊接/桥接 | 不知道「表示」存在；行从哪来、什么时候换掉表示，不在它的职责内 |
| `dc_lod_multilevel.rs` `DcMultiLevelTransition` | 两条 rail 之间的 `|ΔLOD| = d ∈ 1..=8` 阶梯 | 同上，只认 rail |
| `dc_lod_transition.rs` `DcTransitionSeam` | 2:1 单级接缝 | 同上 |

`docs/prism_world_system_implementation_zh.md` 的 M6 未完成清单（第 451 行）写着：
「多表示产品接线、GPU 侧混合 LOD 过渡与 GPU vertex morph、实际 `prism_render_scene`
renderer graph 接入仍未完成」。其中 GPU morph 与多级接缝已由后续切片补上（M6 第 300–304 行），
**多表示切换仍然空着**：仓库里没有任何代码在某个时刻把「这个 region 由 heightfield 生产」
换成「这个 region 由 DC 生产」，也没有任何代码保证换的瞬间那条棱没有裂缝。

所以缺口不是「少一个接缝算法」——接缝算法已经有两套且都带闭式与预算；缺口是
**接缝两侧的行由谁来产生、切换的原子性由谁保证、以及切换方向不影响结果这一条由谁证明**。

---

## §1 表示描述与切换契约

### §1.1 `RegionRepresentation`

```text
RegionRepresentation { Heightfield, DualContouring }
  kind() -> RepresentationKind        // Heightfield -> Heightfield, DualContouring -> Sdf
  is_heightfield() -> bool
  from_kind(RepresentationKind) -> Option<Self>   // Voxel -> None
```

`DualContouring` 映射到 `RepresentationKind::Sdf`：DC 提取的输入是规则三维符号场，
这正是 `representation.rs` 里 `Sdf` 的定义；`Voxel`（显式体素格式）没有等价的 DC 语义，
因此 `from_kind` 返回 `None` 而不是硬塞一个近似——把「产品格式」和「提取表示」混为一谈
会让后续的预算换算悄悄失真。

### §1.2 `RegionSurface`：切换的输入单元

```text
RegionSurface { tile: TileKey, representation, positions, normals, indices,
                boundary: Option<FaceSeamRow> }
```

一个 region 就是一片 `TileKey`，它只与邻居在**一条** `TileEdge` 上接壤，因此只需要一行
`FaceSeamRow`（`FaceSeamRow` 的采样 `i` 就是棱参数 `i / 2^lod`）。

两种构造路径刻意不对称：

* `RegionSurface::heightfield(tile, positions, normals, indices, edge)`
  自己从格点导出边界行，**不接受调用方自报的行**。格点必须是 `(2^lod + 1)^2` 且
  `lod == tile.level()`，否则返回 `NotASquareLattice` / `BoundaryLodMismatch`，
  绝不重采样。理由：heightfield 侧的边界顶点是**推导得出来的**，若允许外部传入，
  就等于允许调用方把一条不属于这张网格的行接到它身上，裂缝会以「输入错误」的形式隐藏。
  行内偏移沿用 `bake.rs` 的 `z * side + x` 序：West `i*side`、East `i*side + side-1`、
  South `i`、North `(side-1)*side + i`。
* `RegionSurface::dual_contouring(tile, positions, normals, indices)` 得到的边界是 `None`，
  必须由提取器产出的行通过 `with_boundary_row(row)` 装上（校验 `edge` 与 `lod`）。
  DC 顶点不在 heightfield 格点上，这一行是两侧**唯一**能对齐的地方，所以它是输入而非推断。

`with_boundary_row` 的三种拒绝（`BoundaryAlreadySet` / `BoundaryEdgeMismatch` /
`BoundaryLodMismatch`）都发生在切换之前，属于「构造就不合格」，与 §4 的预算拒绝
是两类不同性质的失败，测试分开覆盖。

### §1.3 `switch_representation`：切换本身

```text
switch_representation(state: &mut RepresentationSwitchState,
                      next: RegionSurface,
                      neighbor: &FaceSeamRow,
                      policy: TransitionBandPolicy,
                      limits: FaceSeamLimits,
                      out: &mut TransitionBuffers)
    -> Result<RepresentationSwitchReceipt, RepresentationTransitionError>
```

语义是**换表示，不是重建几何**：`state` 只持有当前 active 的 `RegionSurface`，
切换成功后 active 变成 `next`，然后把这一次的接缝（池 + 三角形 + 两侧映射）追加到
调用方缓冲。它不重算 `next` 的任何内部顶点——那属于提取器；`next` 是调用方按自己的
提取路径产出的产物。正是这一条让 A→B→A 逐位无损：反向切换不是「从 B 反推 A」，
而是回到同一个 A 值。

`RepresentationSwitchReceipt` 把这一次切换的全部可核对量交出去：
`previous()`/`active()`/`stitch()`/`forecast()`/`stats()`/`lod_delta()`/`pool_base()`/
`pool_vertices()`/`band_triangles()`/`shared_vertices()`/`max_seam_gap()`/
`region_to_pool()`/`neighbor_to_pool()`。

---

## §2 过渡带：复用同一套接缝规则

### §2.1 两种策略是两种不同的义务

| 策略 | 几何主张 | 委派的既有函数 | 三角形 | 谁保证无裂缝 |
| --- | --- | --- | --- | --- |
| `SharedVertices` | 两侧边界顶点**就是同一批点** | `weld_face_seam` | **0** | 池里只有一个位置，不存在第二个可分歧的坐标 |
| `GeneratedBand` | 两侧边界允许不同 | `bridge_face_seam` → `DcMultiLevelTransition` | `3·S·(2^d−1)` | 阶梯把细侧边界整环保留、粗侧落在 level 0，中间环只有插值 |

`weld_face_seam` 的准入会**证明**「同一批点」这个主张：`max_seam_gap` 之外的偏移直接
`SeamGapExceedsLimit`，`min_normal_cos` 之外的法线直接 `NormalMismatch`，
ΔLOD 超 `FACE_SEAM_MAX_LOD` 直接 `LodDeltaTooLarge`。所以 `SharedVertices` 不是一句
口头承诺，而是一个会被拒绝的不变量。

### §2.2 本模块零接缝谓词

`terrain_representation_transition.rs` 里没有任何比较 gap、比较法线、判 LOD 距离、
算池大小的代码路径——这些全部由 `weld_face_seam` / `bridge_face_seam` /
`DcMultiLevelTransition` 决定。本模块只做两件事：

1. **投影**：把 `RegionSurface` 变成一条 `FaceSeamRow`（heightfield 侧推导、DC 侧由调用方给）。
2. **落盘**：把既有 weld 的 `FaceSeamWeld` 通过 `FaceSeamWeld::append_to` 追加。

这就是「不要另造第二套判定」的实现方式：不是「照着规则再写一遍并对齐」，而是
**只有一套代码**，本层没有第二套可以漂移。

### §2.3 一条棱只允许一个机制（防双重过渡）

同一条棱上，`face_seam`/`dc_lod_multilevel` 的过渡和本层的过渡不能同时生效。做法不是
加一个「已经过渡过」的标志位（跨模块的隐藏状态无法验证），而是让两种机制的**统计量互斥**，
并在测试里断言互斥：

* pool：`band_triangles() == 0`，`shared_vertices() > 0`，`out.indices().is_empty()`；
* band：`band_triangles() > 0`，`shared_vertices() == 0`，且两侧映射**没有公共值**
  （`region_to_pool ∩ neighbor_to_pool = ∅`）。

再加两条结构性保证：band 的 `delta == 0` 由既有 `DcMultiLevelSeam::new` 直接拒
（`LodDeltaZero`，本层不自己判）；pool 与 band 的入口是同一个 `policy` 参数，
一次切换只能选一个，`TransitionStitch` 在 receipt 里如实回报选中的那个。

### §2.4 方向无关性

`weld_face_seam` 的池取「较细的一行」，同 LOD 时走
`coarse_is_source = source.lod() < neighbor.lod()` 的 else 分支，即 `(coarse, fine) = (neighbor, source)`
——**池就是 source 行本身**，`source_to_welded` 是恒等 `0..n`。

本模块因此**永远把 region 行作为 `source`** 传入。于是「从 heightfield 切到 DC」与
「从 DC 切到 heightfield」在同一条棱、同一批采样上产生同一个池，方向不进入结果。
这不是巧合而是该断言的直接后果，测试把它写成显式证据（24 条有向棱 × 双向）。

---

## §3 闭式

记 `S = 2^coarse_lod`（粗侧段数）、`d = |ΔLOD|`、`e = 1`（开放 rail）。

`predict_transition(policy, region_lod, neighbor_lod)` 是纯函数，切换前就能给出：

**`SharedVertices`**（与 `face_seam.rs` 的 `pool_len`/`work_units`/`peak_bytes` 同式）

```text
pool_vertices   = 2^max(lod_r, lod_n) + 1
shared_vertices = 2^min(lod_r, lod_n) + 1
band_triangles  = 0
peak_bytes      = 48·pool_vertices + 4·(row_r + row_n)
work_units      = 8·pool_vertices + 8·shared_vertices
```

**`GeneratedBand`**（与 `DcMultiLevelTransition` 的 `derive_counts` 同式）

```text
S               = 2^coarse_lod
pool_vertices   = S·(2^(d+1) − 1) + (d + 1)
band_triangles  = 3·S·(2^d − 1)
peak_bytes      = 24·pool_vertices + 60·band_triangles
```

实测（`generated_band_counts_match_the_closed_form`，region LOD 4，`d = 1,2,3`）：

| `d` | `S` | 闭式 `T` | 实测 `T` | 闭式 `V` | 实测 `V` | `out.indices().len()` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 24 | 24 | 26 | 26 | 72 |
| 2 | 4 | 36 | 36 | 31 | 31 | 108 |
| 3 | 2 | 42 | 42 | 34 | 34 | 126 |

「实测」是 `receipt.band_triangles()` / `receipt.pool_vertices()`，它们直接来自
`DcMultiLevelTransition` 的 `stats()`——也就是说闭式、阶梯统计、发布出去的索引流
三方一致，缺一条就会被断言抓住。

`SharedVertices` 在 LOD 3 上实测：`pool_vertices == shared_vertices == 17`、
`band_triangles == 0`、`max_seam_gap == 0.0`、`out.len() == 17`、`out.indices().is_empty()`。

### §3.1 为什么这不会留下 T 形接点

* pool：池里每个边界采样只有一个顶点，两侧的索引映射（`region_to_pool` /
  `neighbor_to_pool`）指向同一个下标。T 形接点需要「一个顶点落在另一条边的内部」，
  而这里根本没有第二条边——两侧共享同一条折线。
* band：`DcMultiLevelTransition` 的阶梯在 level `d` 上**整环等于细侧 rail**，
  在 level 0 上整环等于粗侧 rail，中间环是 `P(i,j) = lerp(chord, fine[j<<(d−i)], i/d)`。
  边界边只由 level 0 与 level d 的顶点构成，细侧顶点全部出现、粗侧顶点全部出现，
  没有顶点落在边界边内部，故无 T 形接点。这一性质由既有模块保证并已有独立测试；
  本层只委派，不重新论证，也不重新实现。

---

## §4 fail-closed 预算与原子性

### §4.1 预算不新增第二套

`FaceSeamLimits` 原样作为切换预算：`max_vertices` / `max_triangles` / `max_work_units` /
`max_bytes` / `max_abs_coordinate` / `max_seam_gap` / `min_normal_cos`。
不引入 `RepresentationSwitchLimits`，因为两套预算必然漂移，而 drift 的表现是
「某一侧以为还在预算内」。

准入发生在**分配之前**，顺序就是既有顺序（`check_limits` → 配对 → 坐标 →
ΔLOD → 顶点 → work → 字节 → 逐采样 gap/法线）。本层在它之前只加四个纯函数判定，
全部不分配：

```text
RepresentationUnchanged   // previous == next.representation()
TileMismatch              // 不是同一个 region
MissingBoundaryRow        // next 没有边界行
ForecastMismatch          // 既有 weld 的统计量与 predict_transition 不一致
```

`ForecastMismatch` 是刻意保留的：它把「纯函数预测」和「真实 weld」绑在一起，
一旦闭式与实现漂移，切换会拒绝而不是发布一个数目对不上的池。

### §4.2 原子性

```text
1. 读 previous / active（失败即返回）
2. RepresentationUnchanged / TileMismatch / MissingBoundaryRow
3. predict_transition（纯函数）
4. weld_face_seam 或 bridge_face_seam  —— 在本地构造，不碰调用方缓冲
5. ForecastMismatch 校验
6. out.append(&weld)  —— 既有 append_to：先 reserve 三项，再 extend
7. state.active = next —— 最后一步
```

任何 `?` 都在第 7 步之前返回，因此「切换失败 ⇒ 世界/网格状态不变、输出缓冲逐位不变」
是控制流性质，而不是靠测试碰运气。第 6 步的 `append_to` 本身就是 fail-closed 的
（`IndexOverflow` / `TargetMismatch` / `AllocationFailed` 都在 extend 之前，
且它已经先把三段 reserve 完），所以不存在「追加了一半」的中间态。

### §4.3 每项减一的实测

`shared_pool_budget_minus_one_is_refused` 六个字段、`band_budget_minus_one_is_refused`
五个字段，各自把预算收紧到「差一」，断言必须被拒、拒绝原因必须是对应的那个枚举，
并且 `published(&out)` 与拒绝前逐位相同、`surface_bits(state.surface())` 与拒绝前逐位相同：

| 字段 | 收紧方式 | 拒绝名 |
| --- | --- | --- |
| `max_vertices` | `measured − 1` | `VertexLimit` |
| `max_triangles`（band） | `measured − 1` | `TriangleLimit` |
| `max_work_units` | `measured − 1` | `WorkLimit` |
| `max_bytes` | `measured − 1` | `ByteLimit` |
| `max_abs_coordinate` | `next_down(measured)` | 坐标拒绝 |
| `max_seam_gap` | `0.5 × measured` | `SeamGapExceedsLimit` |
| `min_normal_cos` | `0.5 × (1 + measured)` | `NormalMismatch` |

**浮点两项为什么不是严格 −1 ulp**：`weld_face_seam` 自己会重算距离与点积，
1 ulp 的收紧落在它自己的取整范围内，实测表现为「预算看着更紧、却仍然准入」，
于是先触发的是法线拒绝——这会把证据变成一条假结论。因此浮点两项按
「测量值的一半」收紧（严格低于 gap、严格高于余弦），整数四项严格 −1。
`max_abs_coordinate` 属于可以严格 −1 ulp 的一类：它比较的是同一批 `f32` 的原始
`abs()`，中间没有算术，`next_down` 一定严格更小。

---

## §5 确定性

* 所有**判定**都是整数：LOD、`ΔLOD`、段数 `2^lod`、格点下标、池大小、三角形数。
  浮点只出现在坐标搬运与法线归一化，不参与任何分支；唯一涉及浮点的分支是既有的
  gap / 余弦准入，本层没有改也没有加。
* 同一输入两次运行逐位相同（`two_runs_are_bitwise_identical`）：整条
  X→A→B→A 轨迹（三次切换的池、索引、两侧映射、计数、提交的 surface）全等。
* A→B→A 逐位回到初态（`reverse_switch_reproduces_the_first_seam_bitwise`）：
  池、三角形、两侧映射、计数、提交的 `RegionSurface` 全部 `PartialEq` 相等，
  且两次的 `positions()` 是同一个流——因为切换从不重建几何（§1.3）。

---

## §6 证据（真实执行）

| 要求的证据 | 测试 | 实测 | 结论 |
| --- | --- | --- | --- |
| 切换后边界无裂缝（逐点 `f32 ==`） | `shared_vertices_switch_shares_every_boundary_vertex_bitwise` | LOD 3，17 个采样；`bits(out.positions()[region_to_pool[i]]) == bits(row[i].position)` 与邻居侧同样成立；`max_seam_gap == 0.0` | 两侧在池里指向**同一个**顶点，无第二个位置 |
| 过渡三角闭式 = 实测 | `generated_band_counts_match_the_closed_form` | `d=1,2,3` → `T = 24/36/42`、`V = 26/31/34`、`indices = 72/108/126` | 闭式、阶梯 `stats()`、发布流三方一致 |
| A→B→A 逐位相同 | `reverse_switch_reproduces_the_first_seam_bitwise` | 池 / 三角形 / 两侧映射 / 计数 / surface 全等 | 不做有损重建 |
| 同一棱不双重过渡 | `one_edge_is_stitched_by_exactly_one_mechanism` | pool: `T=0, shared>0, indices 空`；band: `T>0, shared=0`，且两侧映射无公共值 | 只由一侧负责 |
| 预算每项减一被拒 + 缓冲逐位未变 | `shared_pool_budget_minus_one_is_refused`（6 项）、`band_budget_minus_one_is_refused`（5 项） | 11 项全部拒绝且拒绝名匹配；`published(&out)` 与 `surface_bits(state.surface())` 逐位不变 | fail-closed |
| 切换失败状态不变 | `a_refused_switch_leaves_the_region_bitwise` | 失败后 active 表示、surface 三流、输出缓冲均逐位不变 | 原子 |
| 确定性 | `two_runs_are_bitwise_identical` | 两遍轨迹全等 | 同输入同输出 |
| 24 条有向棱 | `every_face_edge_transitions_deterministically` | 6 face × 4 edge × 双向 = 48 次切换，全部 `T=0`、`gap=0`、池覆盖整条棱 | 无方向/无面别特例 |

`text/unit/terrain_representation_transition_tests.rs` 共 **17 项**：
上面 8 项之外还有 `heightfield_row_is_derived_from_the_baked_lattice`（真实
`HeightfieldTile::from_encoded_samples` + `HeightfieldMesh::build`，四条棱的行与
`mesh.positions()/normals()` 逐位相同）、`heightfield_lattice_must_match_the_region_lod`、
`band_is_refused_across_equal_lods`、`band_fills_the_offset_that_the_pool_refuses`、
`switch_refuses_the_active_representation`、`switch_refuses_another_region`、
`switch_refuses_a_surface_without_a_boundary_row`、
`boundary_row_must_match_the_region_face_and_lod`。

crate 级：`cargo test -p prism_world_terrain --features mesh --offline` →
**242 passed / 0 failed**（= 225 + 17）；`--no-default-features` → **238 passed / 0 failed**
（= 221 + 17）。`cargo fmt -- --check` 通过。`cargo clippy ... -D warnings` 在本模块与
其测试上零告警（crate 既有 10 条如实保留：`dual_contouring.rs` 4、`planet_publication.rs` 3、
`bake.rs` 2、`planet_mesh.rs` 1）。

---

## §7 未完成边界（明确不做的）

* **不生成几何**。两种表示的内部几何仍由各自 extractor 生产（`HeightfieldMesh::build` /
  `DualContouringMesh::build`）。本层不做顶点插值、不做简化、不做重采样。
  所以「heightfield 内部被换成 DC 内部」这一步不在本层，本层只负责切换**那一刻的接缝**。
* **不做坐标变换**。两侧行必须在同一帧；跨 face 的朝向差异由既有的
  `face_seam_neighbor` 吸收，本层不引入新的帧。
* **一条棱一个 receipt**。一个 region 若四条棱都要过渡，需要四次调用与四条邻居行；
  多次调用的顺序与「先切哪条」由调用方负责，本层不提供事务跨多条棱。
* **不接产品**。`prism_render_scene` 尚未消费 `RepresentationSwitchReceipt`；
  预算仍是 `FaceSeamLimits`，没有把 `RepresentationWork`（`work_units`/`bytes`）
  接进切换成本，所以「按产品预算 fail-closed」这一步仍属 M6 未完成清单。
* **`Voxel` 无对应项**：`RegionRepresentation::from_kind(Voxel) == None`，
  体素表示到 DC 的过渡没有建模。
* **不做 LOD 承接的跨块推导**：本层承接的是「朝向邻居的那一条棱」的 LOD 关系，
  不推导子块/父块之间更宽的 LOD 阶梯。

---

## §8 决策记录

| 决策 | 备选 | 为什么 |
| --- | --- | --- |
| 默认 `SharedVertices`（共享边界顶点 + 顶点吸附） | 一律生成过渡带几何 | 池里只有一个位置，裂缝与 T 形接点**结构性**不可能，且三角形为 0（无额外几何、无额外预算）；代价是两侧必须真的重合，而这正好被既有 weld 的 gap/法线准入证明。band 只在两侧合法不同时才用。 |
| 需要 band 时**委派** `bridge_face_seam` | 在本层新写一套带几何 | 阶梯的层级、绕序、T 形接点、闭式已经由 `dc_lod_multilevel` 证明并有 18 项测试；重写等于制造第二套判定，而「双重过渡」正是任务要求排除的失败模式。 |
| region 行永远作为 `source` | 按方向交换 source/neighbor | `weld_face_seam` 同 LOD 时池取 source，固定 source 就得到方向无关的池，A→B→A 的逐位性来自这一条而不是巧合。 |
| `DualContouring` → `Sdf` | 新增一个 `RepresentationKind::DualContouring` | 不改既有公开枚举（会破坏 `representation.rs` 的匹配式）；DC 的输入本来就是符号场，`Sdf` 是准确的那个成员。 |
| 预算复用 `FaceSeamLimits` | 新建 `RepresentationSwitchLimits` | 两套预算必然漂移，且漂移表现为「以为还在预算内」，是 silent 违约；复用让切换与静态接缝共享同一条准入。 |
| 浮点预算按「一半」收紧 | 严格 −1 ulp | 实测 −1 ulp 会先触发法线拒绝（密封自己重算距离/点积），结论会变成假证据；整数项仍严格 −1。 |
| 拒绝 `NonSquareLattice` 而不重采样 | 用最近邻/双线性对齐到 `(2^lod+1)^2` | 重采样会让 heightfield 侧的边界顶点不再等于 `mesh.positions()` 里的那个 `f32`，无裂缝就退化成「容差内无裂缝」。宁可在构造期拒绝。 |
