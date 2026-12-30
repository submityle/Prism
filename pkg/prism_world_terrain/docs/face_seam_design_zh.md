# Cube-Sphere 跨 face 接缝（棱配对 / 定点参数变换 / 顶点焊接）设计

- 版本：Prism 0.1.0
- 适用引擎：Prism `pkg/prism_world_terrain`（engine-neutral，`no_std + alloc`，CPU）
- 状态：SHIPPED（24 条有向 face 棱的配对 + 精确整数参数变换 + 面棱顶点焊接/索引共享 + 跨缝法线合并规则 + 法线跨缝平滑带，全部为 CPU 拓扑层）；PLANNED（GPU/RHI 与 renderer graph 接线、跨 face 的真实 dual-contouring 边界桥接策略调参、跨 face 接缝的实际渲染帧验收）
- 代码：`src/face_seam.rs`（1194 行）+ `src/face_seam_normal_band.rs`（§10 平滑带）；测试：`text/unit/face_seam_tests.rs`（20 项）+ `text/unit/face_seam_normal_band_tests.rs`（20 项）
- 依赖：只读复用 `src/tile.rs` 的 `TileEdge`、`src/cube_sphere.rs` 的 `CubeFace`、`src/dc_lod_transition.rs` 的 `DcFaceParam` / `DcTransitionRail` / `DcTransitionRailVertex`、`src/dc_lod_multilevel.rs` 的分层阶梯；**不修改其公开签名与语义**
- §12 八维评估见 §8

## 1. 范围

补齐 M6 缺口「跨 cube-sphere face 的 LOD 接缝未完成」。`dc_lod_transition.rs`（2:1）与 `dc_lod_multilevel.rs`（任意 `|ΔLOD| ≤ 8` 的嵌套阶梯）解决的是**同一个参数域内**的接缝：一套 `DcFaceParam`、一套采样约定、一套格点。六个 face 是六个独立参数域，同一条 cube 棱上的同一个球面点，在两个 face 里带着两个不同的 `DcFaceParam`，且两个 face 沿棱的行走方向可能相反。因此跨 face 需要三样同域内接缝不需要的东西：

1. 全函数 `(face, edge) -> (face, edge, orientation)`，含 90° 的 `u`/`v` 转置与沿棱的镜像翻转；
2. 棱上参数点两侧的**精确定点**变换，`A→B→A` 逐位恒等（不用 eps）；
3. 顶点焊接：同一个球面点在两侧落成**同一个顶点索引**，使裂缝在结构上不可能。

交付（均在本切片内）：

- 棱配对 `face_seam_neighbor`（24 条有向棱全覆盖、对合、与已发货 `tile.rs` 跨 face 表逐项一致）；
- 定点参数 `SeamParam`（30 位小数 + `reversed = ONE - t`）与格点变换 `FaceSeamNeighbor::{map_param, map_lattice}`；
- 两种拓扑入口 `weld_face_seam`（焊接、共享索引、不发三角形）与 `bridge_face_seam`（两侧不重合时复用已发货分层阶梯补带）；
- 跨缝法线规则：共享顶点法线 = 两侧法线的单位角平分线；绕序由阶梯按同一法线判定，不翻转；
- fail-closed 预算 `FaceSeamLimits` / 统计 `FaceSeamStats` / 错误 `FaceSeamError`（7 个新变体 + 24 个 `DcMultiLevelError` 变体 `From` 映射，不扩既有枚举）；
- 法线跨缝平滑带 `smooth_face_seam_normals`（§10）：接缝仍走 `weld_face_seam` 的角平分线，接缝两侧各 `band_width` 圈内按格距离整数加权向池法线收拢，圈外原样；
- 可执行证明：20 项单元测试（24 条棱 × 7 个 LOD/格点组合 × 全部相邻面组合）。

**不含**（有意留给后续切片）：GPU 侧接线与 vertex morph、跨 face 的 dual contouring cell 分解（焊缝两侧本就是一个 cell 的边界，不是两个 cell）、跨 face 接缝的渲染帧时/画质验收。

## 2. 与既有模块的分工

| 模块 | 负责 | 与本模块的关系 |
|---|---|---|
| `src/dc_lod_transition.rs` | 同域内 `|ΔLOD| = 1` 的 2:1 fan（3 三角/段）、`DcFaceParam`、rail 契约 | 被 `bridge_face_seam` 直接复用（经分层阶梯的 `d=1` 路径）；本模块不重新实现 fan |
| `src/dc_lod_multilevel.rs` | 同域内 `|ΔLOD| ≤ 8` 的嵌套阶梯、合成环闭式公式 | `bridge_face_seam` 把两侧 rail 都抬到细格后**整体委派**给它 |
| `src/tile.rs` | 面内 tile 索引与跨 face tile 邻接（`neighbor_with_edge` / `neighbor_edge_index`） | 只作为**外部 oracle**：本模块的配对表在 24 条棱上与它逐项比对（测试 `pairing_matches_the_shipped_cross_face_table`） |
| `src/cube_sphere.rs` | face→cube 方向映射、`FaceUv` 范围校验 | 只读依赖；本模块的定点参数与它自己的 `edge_coordinate` 约定一致 |
| `src/face_seam.rs`（本模块） | 跨 face 棱配对、定点参数变换、顶点焊接与索引共享、跨缝法线合并 | 不触碰上述任何文件的实现 |

## 3. 契约与不变量

### 3.1 定点参数（为什么是整数）

一个 LOD `L` 的行有 `2^L + 1` 个采样，采样 `i` 位于 face 参数 `2i / 2^L - 1`，沿棱的进度是 `t = i / 2^L`。`SeamParam` 把 `t` 存成 `u32` 定点数，`FACE_SEAM_PARAM_BITS = 30` 位小数，`FACE_SEAM_PARAM_ONE = 2^30`：

- `from_lattice(index, segments)`：要求 `segments` 是 2 的幂且 `segments ≤ 2^30`，`step = 2^30 / segments`，`raw = index * step`（**精确**，无舍入；`checked_mul` 防溢出）；
- `to_lattice(segments)`：`raw % step == 0` 才转换，否则 `ParamNotRepresentable` —— 它**从不四舍五入**，所以「落不进对侧格点」必然是一个显式错误，而不是一个悄悄偏移的顶点；
- `reversed = ONE - t`：在 `u32` 上 `2^30 - (2^30 - t) == t`，所以对**每一个**可表示值都是逐位对合。这是 `A→B→A` 不需要 eps 的根因。

30 位而非常见的 24/16 位：`|ΔLOD| ≤ 8` 时最细格是 `2^8`，加上后续可能的 `2^12` 级细分仍有余量；`u32` 减法是单指令，`ONE - t` 不会溢出（`t ≤ ONE`）。

### 3.2 行契约 `FaceSeamRow`

- `lod ≤ FACE_SEAM_MAX_LOD = 30`，`vertices.len() == 2^lod + 1`，否则 `LodOutOfRange` / `RowDoesNotCoverEdge`；
- 每个顶点的 `position` 与 `normal` 三分量必须有限（`NonFiniteVertex`），法线长度必须 `> 0` 且有限（`DegenerateNormal`）；
- **不**校验采样点是否真落在该棱的球面像上：这需要调用方的地形/半径函数，模块只做坐标范围（`max_abs_coordinate`）与两侧一致性校验。这是显式边界，写在 §9「已知未覆盖项」。

### 3.3 两种拓扑，由调用方选，模块不猜

| 情形 | 入口 | 结果 |
|---|---|---|
| 两侧采样**同一批球面点**（同 LOD，或跨 face 的 LOD 不同但边界点重合） | `weld_face_seam` | 池化较细行，较粗行的采样被识别为较细行的采样；两侧共享同一索引；**不发三角形** |
| 两侧是**两条不同**折线（各自 dual-contouring 优化后的边界顶点，位置接近但不重合） | `bridge_face_seam` | 两侧都抬到细格，用已发货分层阶梯补带；返回带三角形的 `FaceSeamWeld` |

为什么不能把「重合的两条 rail」直接喂给已发货阶梯：阶梯的每个 band 用 3 三角/段的 fan，第一颗是 `(corner, corner_next, far)`，重合时 `far` 与 `corner_next` 同位置 ⇒ 零面积 ⇒ 阶梯按契约返回 `DegenerateTriangle`；且合成环是 `lerp(coarse, fine, ℓ/d)`，重合时恒等于同一个点，整个带退化。所以**重合必须走焊接**，`bridge_face_seam` 对同 LOD 返回 `LodDeltaZero`、对重合行返回 `DegenerateTriangle`，二者都是「该走另一条路」的明确信号，不是静默降级。

### 3.4 预算与失败语义

- `check_limits` 在**任何分配之前**跑：`max_abs_coordinate` 必须有限且正，`max_seam_gap` / `min_normal_cos` 必须有限（`LimitsInvalid`）；
- 计数用闭式公式 + `checked_*`：`weld` 的 `work = pool·8 + shared·8`、`peak = pool·48 + (src_len + nb_len)·4`；溢出报 `SizeOverflow`；越过预算报对应 `BudgetExceeded` 变体；
- 全 `Result`；`FaceSeamError` 新增 7 个变体（`LodOutOfRange`/`RowDoesNotCoverEdge`/`FaceEdgeMismatch`/`ParamNotRepresentable`/`SeamGapExceedsLimit`/`NormalMismatch`/`LimitsInvalid`），其余 24 个由 `impl From<DcMultiLevelError>` **全函数**映射（含 weld 走不到的分支，保证映射不漏项），既有枚举一字未改。

## 4. 面棱配对与参数变换

### 4.1 坐标系与约定

`cube_sphere` 的 face→cube 映射（只读依赖）：

```
+X: [ 1,  v, -u]    -X: [-1,  v,  u]    +Y: [ u,  1, -v]
-Y: [ u, -1,  v]    +Z: [ u,  v,  1]    -Z: [-u,  v, -1]
```

棱的采样约定沿用 `planet_mesh::edge_coordinate`：West/East 沿 `+v`、South/North 沿 `+u`，`index ∈ [0, segments]`，`offset = 0` 是棱的起点。于是面棱采样 `i` 的 `DcFaceParam` 是 West `(0, i)`、East `(segments, i)`、South `(i, 0)`、North `(i, segments)`，`FaceEdge::param` 直接给出。

### 4.2 邻接推导

一条 cube 棱被两个面共享，所以配对必然是 24 条有向棱上的 12 对。三项结论都可从上面的映射表逐行推出，不依赖记忆：

1. **哪个面**：棱是「该面的这条边」，它属于按该边法向翻过去的那个面。例如 `+X` 的 West 边（`u = -1`）落在 `x = -1` 平面上，由 `-X`? 不是——`+X` 的 West 边 `u = -1` 映射成 `[1, v, 1]`，即 `z = +1` 平面，故邻居是 `+Z` 的 East 边（`u = +1 → [1, v, 1]`）。逐行推导得到完整 24 项表（见 4.3）。
2. **是否转置**：`transposed == (axis(edge) != axis(neighbor_edge))`，`axis` 为 West/East → `V`、South/North → `U`。它只由两个棱标签决定，因此**由代码推导**而不是抄表，表与推导不可能漂移。
3. **是否镜像**：沿棱的行走方向由 `T = N × B`（切线 = 法线 × 副法线）的符号决定。取每个面固定的 `+u`/`+v` 采样方向后可得闭式判据
   `reversed == (is_positive(edge) == is_positive(neighbor_edge))`，其中 `is_positive = matches!(East | North)`。
   直觉：East/North 的采样方向相对共享棱的同一物理方向是 `+S`，West/South 是 `-S`，两者同号则同向、异号则反向。

### 4.3 24 项配对表（`face_seam_neighbor`）

`R` = `reversed`，`T` = `transposed`（由 4.2 第 2 条推导，表中省略）。

| source | neighbor | R | | source | neighbor | R |
|---|---|---|---|---|---|---|
| +X West | +Z East | · | | −Y West | −X South | · |
| +X East | −Z West | · | | −Y East | +X South | R |
| +X South | −Y East | R | | −Y South | −Z South | R |
| +X North | +Y East | · | | −Y North | +Z South | · |
| −X West | −Z East | · | | +Z West | −X East | · |
| −X East | +Z West | · | | +Z East | +X West | · |
| −X South | −Y West | · | | +Z South | −Y North | · |
| −X North | +Y West | R | | +Z North | +Y South | · |
| +Y West | −X North | R | | −Z West | +X East | · |
| +Y East | +X North | · | | −Z East | −X West | · |
| +Y South | +Z North | · | | −Z South | −Y South | R |
| +Y North | −Z North | R | | −Z North | +Y North | R |

对合性可直接查表验证：`+X West → +Z East`，而 `+Z East → +X West`；24 条有向棱两两配对，恰 12 对无向 cube 棱。

### 4.4 参数变换的闭式

参数是「沿棱从起点到终点的进度」，与它挂在 `u` 轴还是 `v` 轴无关：转置只改变坐标轴归属（由 `FaceSeamNeighbor::edge` 携带），不改数值。因此

```
map_param(t)      = R ? ONE - t : t
map_lattice(i, S, N) = R ? N - i·(N/S) : i·(N/S)      // N/S 必须是 2 的幂
```

其中 `N/S` 为 LOD 比。实现刻意走「格点 → `SeamParam` → 反向格点」两跳而非直接算整数，这样「对侧格点不含源格点」会被 `to_lattice` 的整除检查抓到（`ParamNotRepresentable`），而不是悄悄错位。

### 4.5 恒等与角点证据（测试引用）

- **逐位恒等**：`parameters_reflect_exactly_and_reject_gaps` 对 `t ∈ {0, 1, 3, 7, ONE/2, ONE-1}` 及全部幂次 `segments ∈ {1,2,4,8,2^30}` 断言 `t.reversed().reversed() == t`（`u32` 逐位）、`map_param` 复合逆配对回到原值；非格点值 `to_lattice` 必须报错。
- **格点往返**：`lattice_map_follows_the_ratio_and_round_trips` 对 24 棱 × `ΔLOD ∈ 1..=3` × `index ∈ 0..=S` 断言映射等于上式、且逆配对映射回原索引。
- **四角点**：`corners_pair_with_corners` 对 24 棱 × 两端 = 48 次角点入射断言角点只与角点配对；48 次入射只落到 **8 个可区分角点**、每点恰好 **6 次**（3 条无向边 × 2 面），与 cube 的角点数/角点度数一致。`SeamParam::is_corner`（`raw == 0 || raw == ONE`）在角点处逐位判断，不用阈值。
- **翻转方向**：`lattice_map_follows_the_ratio_and_round_trips` 断言 `R` 时 `index=0 → N`、`index=S → 0`，即翻转端到端；`bridge_mirrors_a_reversed_pairing_into_ascending_lattice_order` 在 `+X South`（`R`）上断言池序号同时等于 `S − i` 与 `fine_base + (N − i)`。

### 4.6 为什么不用 eps

两侧对同一个球面点分别调用 `cube_sphere::face_uv_to_direction`，得到的是同一个 3 元浮点三元组，但某一侧的面映射会把 `+0.0` 变成 `-0.0`（例如 `-X` 的 `-u`）。因此跨 face 的**位置**比较用 `f32` 的 `==`（`-0.0 == 0.0` 为真且完全精确），**参数**比较用 `u32` 的位相等。两者都不需要容差；唯一用容差的是 §6 的法线（因为两侧法线是输入属性而非同一次求值）。

## 5. 面棱顶点焊接与索引合并

### 5.1 池 = 较细的一条行

```
coarse_is_source = source.lod() < neighbor.lod()
(coarse, fine)   = coarse_is_source ? (source, neighbor) : (neighbor, source)
```

同 LOD 时 `coarse_is_source == false` ⇒ `fine = source`，于是池的顶点序**就是 source 的采样序**，`source_to_welded` 退化为恒等 `0..n`。这是刻意的 tie-break：同 LOD 焊接的常见调用是「以本 face 为准，把邻居并进来」，退化为恒等让调用方无需额外映射。

### 5.2 索引映射

- 池 `positions[j] = fine.vertices()[j].position`（逐位拷贝，不改一个 bit）；
- `source_to_welded` / `neighbor_to_welded` 按「该行是 fine 还是 coarse」分别取 `[0..n]` 或 `map_lattice(k, coarse_segments, fine_segments)`；
- `shared_vertices = coarse_segments + 1`：较粗行的每个采样都被识别为一个较细采样，故两侧共享的顶点数恰为粗格点数。同 LOD 时 `shared == n`，即 1:1 全共享。

### 5.3 为什么裂缝结构上不可能

裂缝的成因是两侧在同一条接缝上各有一份顶点，位置接近但索引不同。焊接后两侧在接缝处引用**同一个索引**，于是无论下游如何分配三角形，接缝上不存在「两个位置相同但索引不同的顶点」，也不存在 T 形接点（粗侧没有独立顶点）。weld 本身不发三角形：它产出的是顶点池 + 两张索引表，三角形由调用方的面内网格产生，这也是本模块不拥有 cell 分解的原因（见 §2）。

LOD 不同时**不重新发明规则**：`weld` 把粗侧采样顶到细格（conform），与已发货 `dc_lod_multilevel` 的「细侧包围粗侧」格点约定一致；需要真正补带（两侧不重合）时走 `bridge_face_seam`，它按 §3.3 整体委派阶梯。

### 5.4 缝宽与法线校验

即使两侧「应当」是同一点，参数变换正确也不代表输入数据正确（例如调用方给了错位的地形高度）。因此焊接前逐点校验：

- `distance(source_point, neighbor_point) ≤ max_seam_gap`，否则 `SeamGapExceedsLimit`；实测最大值写入 `stats.max_seam_gap`；
- `dot(unit(n_source), unit(n_neighbor)) ≥ min_normal_cos`，否则 `NormalMismatch`。`min_normal_cos = 1.0` 表示要求归一化后逐位一致。

### 5.5 `append_to` 重基

`FaceSeamWeld::append_to(&mut positions, &mut normals, &mut indices) -> Result<u32, FaceSeamError>` 把池整体追加到已有流并返回 base；索引加上 base（`checked_add`，溢出报 `SizeOverflow`），长度不等报 `TargetMismatch` 且**不写入**任何元素（先校验后写入）。

## 6. 法线 / 切线一致性

### 6.1 规则

- **共享顶点**（粗侧识别到细侧的那些点）：池中的法线 = 两侧法线的**单位角平分线**

  ```
  n = normalize(unit(n_source) + unit(n_neighbor))
  ```

  若两侧恰好反向（和向量长度不足），报 `DegenerateNormal` 而不是给一个零向量。
- **只在细侧出现的采样**：保留该侧自己的法线并归一化（另一侧没有对应采样，无「两侧」可平均）。

### 6.2 为什么是平分线

模块不拥有半径场/地形函数，法线是**输入属性**而非可重算的量，因此不能「按同一个球面点重新求法线」。在所有基于两侧输入的规则里，单位角平分线是唯一同时满足 (a) 对称（交换两侧结果不变）、(b) 与法线缩放无关（先归一化）、(c) 可逐位复现（固定次序一次加法 + 一次 `sqrtf`）的规则。它也保证结果落在两法线之间：`dot(n, n_source)` 与 `dot(n, n_neighbor)` 相等，且都不小于两侧余弦的一半。

### 6.3 绕序

- `weld` 不发三角形，因此不引入绕序问题；下游用两张索引表 + 自己的面内绕序即可。
- `bridge` 的绕序由阶梯的 `orient_triangles` 按 `normal` 判定（`facing > 0`），两侧法线在容差内一致 ⇒ 判定一致 ⇒ 不翻转；`R` 造成的采样序反转由 `mirror(index, size, reversed)` 吸收——`build_rail` 把两侧都排成**升序细格序**，因为阶梯会逐点校验 `fine[k·ratio].face_uv == coarse[k].face_uv` 并要求细 rail 是升序，镜像绝不能泄漏到 rail 的参数序里。

### 6.4 证据

- `weld_normal_is_the_unit_bisector_of_both_sides`：池法线对两侧等距（`|cos_left − cos_right| < 1e-4`）、严格小于 `0.9999`（证明确实是平均而非复制某一侧）、且两侧读到的是**同一个顶点的同一组 bit**。
- `cross_face_normals_agree_at_shared_points`：在凹凸球 `r = 1 + 0.25·dx·dy + 0.125·dz` 上，两侧各自用**自己参数域的差分**求法线（棱外侧只能单侧取样，用三点二阶单侧模板 `−3p₀ + 4p₁ − p₂`），断言 `cos > 0.9999`。这是本模块唯一使用容差的断言，理由写在测试注释里：两侧的入内向差分落在接缝的两侧，截断误差是 `O(step²)` 且符号相反。
- `seam_curve_and_normal_agree_across_faces`：两侧接缝**切向量**逐位相等（取 `map_lattice(i±1)` 的两端点，故 `R` 也被镜像吸收），比「法线一致」更强——它证明两侧看到的是同一条空间曲线。

## 7. 可执行证明（20 项，`text/unit/face_seam_tests.rs`）

外部 ABI 断言，不复用被测模块的私有校验器；球面/差分 helper 在本文件内独立实现。

| 测试 | 断言的事实 |
|---|---|
| `pairing_is_total_and_involutive` | 24 条有向 face 棱全覆盖；配对不落在自身；配对是**对合**；恰 12 对无向棱 |
| `pairing_matches_the_shipped_cross_face_table` | 24 棱上与 `TileKey::new(face,0,0,0).neighbor_with_edge(edge)` 与 `neighbor_edge_index` **逐项**一致（level 0 tile 的每条边都是跨 face 边） |
| `paired_samples_are_the_same_sphere_point` | 24 棱 × `segment ∈ {2,4,8}` × 全部 `index`：`P_source(i) == P_neighbor(map(i))` 精确相等（`==`，不是 eps） |
| `lattice_map_follows_the_ratio_and_round_trips` | 24 棱 × `ΔLOD ∈ 1..=3`：映射等于 `R ? N − i·ratio : i·ratio`；逆配对映射回原索引；`R` 时端点互换 |
| `parameters_reflect_exactly_and_reject_gaps` | `reversed` 在 `u32` 上逐位对合（含 `0`、`ONE`、`ONE/2`、`ONE−1`）；`from_lattice`/`to_lattice` 精确；非格点值报 `ParamNotRepresentable`；非 2 幂段数被拒 |
| `corners_pair_with_corners` | 48 次角点入射只落到 8 个可区分角点、每点 6 次；角点判定逐位 |
| `seam_curve_and_normal_agree_across_faces` | 两侧接缝切向量逐位相等；接缝点逐位相等；切向量非退化 |
| `same_lod_weld_shares_every_sample` | 同 LOD：`shared == n`、两侧索引表都是 `0..n`、`source_to_welded` 是恒等、`triangles == 0`、池位置逐位等于 source |
| `same_lod_weld_is_symmetric_under_a_row_swap` | 交换两侧只换名字：池顶点集合逐位相同、`shared`/`welded` 计数相同 |
| `mixed_lod_weld_conforms_the_coarse_row` | `ΔLOD ∈ 1..=3`：`shared = S+1`、粗侧每个索引等于 `map_lattice`、粗侧读到的点就是细侧那一侧的点（跨 face 用 `==`） |
| `weld_normal_is_the_unit_bisector_of_both_sides` | 角平分线：两侧等距、严格小于单侧余弦、两侧读到同一组 bit、只在一侧的采样保留自身法线 |
| `weld_rejects_a_seam_gap_and_a_normal_flip` | 错位点 ⇒ `SeamGapExceedsLimit`（含 `max_seam_gap = 0` 的严格档）；反向法线 ⇒ `NormalMismatch` |
| `bridge_reuses_the_shipped_ladder_byte_for_byte` | 手工按 §5.2/§6.3 规则重建两条 rail 后直接调 `DcMultiLevelTransition::build`：位置/法线**逐位**相等、索引数组逐项相等、三角形数 `= 3·S·(2^Δ − 1)` |
| `bridge_mirrors_a_reversed_pairing_into_ascending_lattice_order` | `+X South`(`R`)：池序号同时等于 `S − i` 与 `fine_base + (N − i)`；细格序是升序而非镜像 |
| `bridge_refuses_equal_lod_and_coincident_rows` | 同 LOD ⇒ `LodDeltaZero`；重合两行 ⇒ `DegenerateTriangle`（证明焊接才是该情形的路径） |
| `rows_validate_their_shape` | 段数不符/多一个采样 ⇒ `RowDoesNotCoverEdge`；NaN 位置、inf 法线 ⇒ `NonFiniteVertex`；零法线 ⇒ `DegenerateNormal`；`lod > 30` ⇒ `LodOutOfRange` |
| `seams_reject_rows_on_unpaired_edges` | 相邻但非配对的棱 ⇒ `FaceEdgeMismatch`（weld 与 bridge 各自 fail-closed） |
| `budgets_fail_closed_before_allocation` | 顶点/work/字节各减 1 全部拒绝且错误对应；精确值全部准入；`max_abs_coordinate = 0/NaN`、`max_seam_gap` 负值 ⇒ `LimitsInvalid`；超界坐标 ⇒ `CoordinateRange` |
| `append_rebases_the_pool_onto_an_existing_stream` | base 等于原顶点数；原前缀逐项不变；索引整体偏移；长度不等 ⇒ `TargetMismatch` 且不写入 |
| `cross_face_normals_agree_at_shared_points` | 凹凸球上两侧各自差分求法线，`cos > 0.9999`、单位长度 |

## 8. 多维质量评估（§12 八维）

| 维度 | 现状 | 依据 / 取舍 |
|---|---|---|
| 性能 | 满足 | 配对是 24 臂 `match`（常数）；参数变换是整数加减与一次整除；焊接 `O(pool + shared)` 单趟；两处入口都在分配前算闭式计数。无 `HashMap`、无排序 |
| 效果 | 满足（CPU 拓扑层） | 24 棱配对与已发货表逐项一致；同 LOD 全 1:1 共享索引 ⇒ 裂缝结构上不可能；跨缝切向量逐位相等；法线在容差内一致、绕序不翻转；渲染帧时/画质不在本切片 |
| 易用性 | 满足 | 两个入口语义互斥且显式（`LodDeltaZero`/`DegenerateTriangle` 就是「换另一个入口」的信号，不静默降级）；`append_to` 一行并入既有索引流；错误与阶梯一一映射，调用方可按既有错误处理 |
| 易维护性 | 满足 | 与既有模块零重复实现：`bridge` 整体委派阶梯，本模块只写配对 + 定点变换 + 焊接；配对表由 24 臂 `match` 给 `face/edge/reversed`，`transposed` 由标签推导，避免两处真值 |
| 易拓展性 | 部分 | 参数宽度是单点常量（`FACE_SEAM_PARAM_BITS = 30`），`ΔLOD` 上限复用 `DC_MULTILEVEL_MAX_DELTA`；非 2 幂 LOD 比与非 cube-sphere 拓扑（如 geodetic/quad-sphere 变体）需新配对表，属有意取舍 |
| 易迭代性 | 满足 | 无 feature 门控，默认与 `--no-default-features` 都编译并通过；新错误变体可增量添加（`From` 映射已全函数，加变体会编译失败提醒补映射） |
| 健壮性 | 满足 | 全 `Result`；预算 fail-closed；缝宽与法线一致性显式校验（错位输入不会被悄悄焊起来）；`checked_*` 覆盖全部 `u32`/`usize` 转换 |
| 安全 | 满足 | crate 级 `#![forbid(unsafe_code)]`；无 `unwrap/expect/panic!/todo!/println!`；索引与 base 相加显式检查溢出 |

**关键取舍 1：焊接而不是「把两条重合 rail 喂给阶梯」。** 阶梯的契约要求两侧是两个不同折线（其自身测试就用 `x = −0.25` 与 `x = +0.25` 的错位 rail）；重合时 fan 首三角零面积，必然 `DegenerateTriangle`。跨 face 的接缝恰恰是「同一条曲线、同一个球面点」，所以正确原语是**顶点同一化**，三角形由各自的面内网格给出。这保住了「不重新发明多级规则」——需要补带时仍然整体委派阶梯。

**关键取舍 2：定点 30 位而不是浮点 + eps。** `reversed = ONE − t` 在整数上是逐位对合，使「`A→B→A` 恒等」成为可证明的等式而不是经验观察；`to_lattice` 的整除检查把「落不进对侧格点」变成显式错误。代价是参数上限 30 位（`2^30` 格），对本引擎的 LOD 深度（≤ 8，实际常用 ≤ 5）有 20 位以上余量。

**关键取舍 3：法线用两侧角平分线而不是重算。** 模块不拥有半径场，法线是输入属性；平分线是唯一对称、缩放无关、可逐位复现的规则，并且天然给出「两侧读到同一组 bit」。

**关键取舍 4：平滑带只改法线，不改拓扑，也不重写角平分线。** §10 的带子把接缝圈**整段交给已发货的 `weld_face_seam`**，只在其结果之上做一圈整数加权：接缝顶点逐位是焊接池法线（证据 ①：24 棱 × 9 采样两侧全 `==`），带内顶点是「自己的法线」与「池法线」的定点权重混合，带外原样。这样做保住了「接缝规则只有一个真值」——若另写一份角平分线，两条路径迟早漂移；代价是平滑带继承 weld 的全部前置校验（缝宽、法线翻转、坐标），错误经 `FaceSeamNormalBandError::Seam` 原样透出。

**已知未覆盖项（PLANNED）**：GPU/RHI 与 renderer graph 接线、GPU vertex morph、跨 face 的 dual-contouring cell 分解（焊缝两侧 cell 是否合并）、真实 dual-contouring 边界顶点的桥接策略调参、跨 face 接缝的渲染帧时与画质验收、非 2 幂 LOD 比、非 cube-sphere 拓扑。法线平滑带的**宽度选择与画质验收**（§10 只交付可复现的加权与预算，`band_width` 取多少由下游按渲染结果定）。

## 9. 验证记录

隔离 target `CARGO_TARGET_DIR=/private/tmp/prism-t-faceseam`，`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`，全部 `--offline`：

- `cargo test -p prism_world_terrain --features mesh --offline` → lib **205 passed, 0 failed**（既有 185 + 本模块 20），`tests/` 目标 0 项，doctest 0 项；
- `cargo test -p prism_world_terrain --no-default-features --offline` → lib **201 passed, 0 failed**（既有 181 + 本模块 20），即本模块不被任何 feature 门控（`face_seam` 不依赖 `mesh`）；
- `cargo fmt -p prism_world_terrain -- --check` → 干净（exit 0）；
- `cargo clippy -p prism_world_terrain --all-targets --no-deps --offline -- -D warnings` → `src/face_seam.rs` 与 `text/unit/face_seam_tests.rs` **0 条**诊断。

限制说明：crate 级 `-D warnings` 仍会因 **10 条既有告警** 失败（`bake.rs` 2、`dual_contouring.rs` 4、`planet_mesh.rs` 1、`planet_publication.rs` 3），这些文件均不在本切片写集内，本轮未改动：

```
src/bake.rs:1552:67                 explicit call to `.into_iter()` in function argument accepting `IntoIterator`
src/bake.rs:1555:67                 explicit call to `.into_iter()` in function argument accepting `IntoIterator`
src/dual_contouring.rs:739:17       the loop variable `axis` is used to index `normal`
src/dual_contouring.rs:794:18       the loop variable `c` is only used to index `a`
src/dual_contouring.rs:801:26       the loop variable `c` is only used to index `a`
src/dual_contouring.rs:959:23       manual implementation of `.is_multiple_of()`
src/planet_mesh.rs:1631:25          returning the result of a `let` binding from a block
src/planet_publication.rs:759:13    this `if` statement can be collapsed
src/planet_publication.rs:863:13    this `if` statement can be collapsed
src/planet_publication.rs:864:17    this `if` statement can be collapsed
```

## 10. 法线跨缝平滑带（`src/face_seam_normal_band.rs`）

### 10.1 要解决的问题

§6 的规则只作用在**接缝顶点**上：棱上两侧的采样被焊成同一个顶点、法线取单位角平分线。离开棱的第一圈顶点仍各按自己 face 的参数域求法线，两侧仍是各自的单侧差分，于是接缝处形成一个二面角——几何上已经无缝（索引共享），光照上仍有一条硬边。§10 补的就是这条边的**法线收拢带**，不动拓扑、不动索引、不发三角形。

### 10.2 定义

- **格距离** `d`：顶点到所属 face 的接缝棱的距离，整数，单位是格点。一条 face 棱在 `segments` 段格下有一条常量轴，`d = |constant − edge.constant_index(segments)|`。接缝圈 `d = 0`，向内依次 `1, 2, …`。用格距离而不是浮点距离，是为了让「第几圈」在整数上确定、与顶点顺序无关。
- **带**：`1 ≤ d ≤ band_width` 的顶点。`band_width ∈ 0..=8`（`FACE_SEAM_NORMAL_BAND_MAX_WIDTH`），`band_width = 0` 时整条规则退化为 §6，逐位等于 `weld_face_seam`。
- **权重**（写死顺序，整数先算再转浮点，两侧对称）：

  ```
  denominator = band_width + 1
  numerator   = denominator − d
  keep        = (denominator − numerator) as f32   // = d
  take        = numerator as f32                   // = band_width + 1 − d
  mixed       = own * keep + seam * take           // seam 为 weld 池法线
  normal      = unit(mixed / denominator)
  ```

  接缝份额 `(band_width + 1 − d) / (band_width + 1)`：`d = 1` 时接缝占 `band_width/(band_width+1)`，`d = band_width` 时只占 `1/(band_width+1)`。权重是**整数比**，所以同一输入重跑、顶点换顺序、两侧互换都逐位可复现。
- **三层规则**：`d == 0` → 焊接池法线逐位复制；`1 ≤ d ≤ band_width` → 上式；`d > band_width` → 输入位原样返回（连归一化都不做，`1.0005` 倍长度就还它 `1.0005` 倍）。
- **顺序无关**：每个采样自带 `lattice: [u32; 2]`，`FaceSeamBandSide::new` 按 `ring * (segments + 1) + along` 的规范序重排，因此输入顺序、镜像顺序、任何置换都不影响输出位；输出流也总是规范序。
- **夹角闭式**（对称镜像模型，两侧法线与角平分线各夹 θ，`d = 1`）：`2 · atan2(sin θ, cos θ + band_width)`。

### 10.3 复用与 fail-closed

- 接缝圈不重写：内部把两侧 `d = 0` 采样装成 `FaceSeamRow`，调 `weld_face_seam`（`max_triangles = 0`、`min_normal_cos = FACE_SEAM_NORMAL_BAND_MIN_SEAM_COS = 0.0`），用 `source_to_welded` / `neighbor_to_welded` 把池法线映射回两侧。缝宽、法线翻转、坐标这些既有校验因此**原样继承**，错误经 `FaceSeamNormalBandError::Seam(FaceSeamError)` 透出。
- 分配前拒绝：`band_width > 8`（`BandWidthOutOfRange`）、`band_width > limits.max_band_width`（`BandWidthExceedsLimit`）、`band_width > min(rings)`（`BandWidthNotCovered`）、`d > 8`（`BandTooDeep`）、格点非 2 幂（`LatticeNotPowerOfTwo`）、格点越界（`LatticeOutOfRange`）、两侧格距不等（`LatticeMismatch`）、棱不配对（`FaceEdgeMismatch`）、环不稠密/缺格/重复（`BandIncomplete`）、非有限（`NonFiniteVertex`）、坐标越界（`CoordinateRange`）、法线长度偏差超 `max_normal_length_error`（`NormalNotUnit`，容差内先归一化）、混合后零长度（`BandNormalDegenerate`）、预算 `VertexLimit/EdgeLimit/WorkLimit/ByteLimit`、`SizeOverflow`、`AllocationFailed`、预算形状不含法（`LimitsInvalid`）。
- **首次写入前**：admission 阶段把带内每个顶点**先试算一遍混合并丢弃**，确认没有 `BandNormalDegenerate`，再 `try_reserve` 并写入。因此任何拒绝都发生在输出缓冲被改动之前——调用方拿到的缓冲逐位保持原样（证据 ④ 直接断言这一点）。
- 闭式预算：`band_edges = 2·segments·(band_width+1)`；`work_units = (source_len + neighbor_len)·8`；`peak_bytes = stride·(56 + 48) + (source_len + neighbor_len)·24`（weld 池点 56 B + 两条接缝行 48 B + 输出 24 B）。
- `smooth_face_seam_normals_into` 追加写：`stats.source_base` / `neighbor_base` 给出两块在调用方缓冲里的起点，前缀逐位不动。

### 10.4 证据（20 项，`text/unit/face_seam_normal_band_tests.rs`）

外部 ABI 断言；测试内的 `frame` / `sphere_point` / `weighted` 全部独立实现，`weighted` 按 §10.2 的算子顺序逐字重写，因此「带内结果等于文档里的权重」是**逐位**断言而不是容差断言。

合成接缝：两侧接缝圈位置与球面点逐位相同，法线各自向自己 face 内倾固定角（`sin θ = 0.5`，即交角 60°），且**每一圈都保持这个倾角**——这是该缺陷最悲观的形态（单环规则压不住），也让每点局部标架严格正交，夹角闭式成立。

| 测试 | 断言的事实（证据编号见 §10.1 之外的括号） |
|---|---|
| `band_width_zero_reproduces_the_weld_bitwise` | **证据 ①**：24 条有向棱 × `segments = 8` × 全部 9 个采样 × 两侧，`band_width = 0` 的输出与 `weld_face_seam` 池法线**逐位相同**（`f32::to_bits`）；`pinned = 2(S+1)`、`smoothed = untouched = 0` |
| `blended_rings_match_the_documented_weight_bitwise` | 带内每个 `(band_width, ring, along)` 的输出与测试按其文档重算的 `mixed/denominator` 再归一化**逐位相同**（共 `Σ_{b=1..8} b·9 = 324` 个 `(band_width, ring, along)` 组合，两侧共 648 次逐位比较） |
| `band_narrows_the_seam_angle_monotonically` | **证据 ②**：`band_width` 从 0 加到 8，`d = 1` 处两侧夹角**严格单调递减**，且与闭式 `2·atan2(sinθ, cosθ+b)` 相差 ≤ `1e-4` rad；`seam_angle_before` 恒为未平滑的 60°（≤ `1e-6`）；最宽带把夹角压到原始的 1/9 以下 |
| `vertex_permutation_is_bitwise_neutral` | **证据 ③**：顶点整体逆序、奇偶交错换序、邻居侧逆序三种输入，输出流与 `stats` **逐位相同** |
| `budget_minus_one_is_rejected_and_leaves_the_buffers_alone` | **证据 ④**：顶点/边/work/字节/带宽五项各取准入值减一 ⇒ 对应 `VertexLimit`/`EdgeLimit`/`WorkLimit`/`ByteLimit`/`BandWidthExceedsLimit`，且预填的源/邻居缓冲**逐位未被改动** |
| `outside_the_band_is_returned_verbatim` | `d > band_width` 的顶点逐位等于输入（含两侧、共 10 个槽位），`untouched = 2·(rings−b)·(S+1)` |
| `non_unit_normals_are_normalised_inside_the_tolerance` | 长度 1.0005 倍的输入被接受，输出的每个法线都是单位长度（≤ `1e-6`） |
| `normals_outside_the_tolerance_are_refused` | 长度 1.5 倍 ⇒ `NormalNotUnit`，且拒绝发生在首次写入前（缓冲逐位不变） |
| `non_finite_and_out_of_range_inputs_are_refused` | NaN 法线/越界格点在 `FaceSeamBandSide::new` 即被拒；坐标超 `max_abs_coordinate` ⇒ `CoordinateRange` |
| `mismatched_lattices_and_edges_are_refused` | 两侧格距不等 ⇒ `LatticeMismatch`；非配对棱 ⇒ `FaceEdgeMismatch` |
| `band_width_caps_are_refused` | 带宽 9 ⇒ `BandWidthOutOfRange`；带宽超调用方上限 ⇒ `BandWidthExceedsLimit` |
| `a_band_deeper_than_the_side_is_refused` | 侧只声明 1 圈却要 2 圈 ⇒ `BandWidthNotCovered` |
| `an_incomplete_or_too_deep_side_is_refused` | 缺一个采样 / 重复一个采样 ⇒ 拒绝；第 9 圈 ⇒ `BandTooDeep`；非 2 幂格点 ⇒ 拒绝 |
| `a_collapsed_blend_is_refused_before_the_write` | 法线取 `+Z`、带内取 `−Z`（混合后精确为零向量）⇒ `BandNormalDegenerate`，且缓冲逐位不变 |
| `an_unusable_budget_shape_is_refused` | `max_abs_coordinate = NaN`、`max_seam_gap < 0`、`max_normal_length_error ≥ 1` ⇒ `LimitsInvalid` |
| `a_seam_gap_past_the_budget_is_refused_by_the_reused_weld` | 邻居接缝圈整体平移 0.5 ⇒ `Seam(FaceSeamError::SeamGapExceedsLimit)`，证明确实走了既有 weld 的校验 |
| `stats_match_the_closed_forms` | 七个计数、`band_edges`、`work_units`、`peak_bytes` 全部等于 §10.3 的闭式，且三组计数恰好划分全部采样 |
| `appending_keeps_the_existing_normals_in_front` | `source_base`/`neighbor_base` 等于原长度；前缀逐位不变；追加块与独立拥有的结果逐位相同 |
| `a_rerun_is_bitwise_identical` | 同一输入连跑两次，两侧输出流与 `stats` 逐位相同 |
| `a_single_ring_side_has_no_angle_to_measure` | 只有接缝圈的侧：`smoothed = untouched = 0`，两个夹角都报 0（没有 `d = 1` 采样可测） |

**证据 ②的角度数字**（`sin θ = 0.5`，闭式 `2·atan2(sinθ, cosθ + b)`，测试断言实测值与它相差 ≤ `1e-4` rad）：

| `band_width` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `d = 1` 处两侧夹角（rad） | 1.047198 | 0.523599 | 0.345439 | 0.257236 | 0.204788 | 0.170062 | 0.145388 | 0.126958 | 0.112671 |
| 同上（度） | 60.0000 | 30.0000 | 19.7922 | 14.7385 | 11.7335 | 9.7438 | 8.3301 | 7.2742 | 6.4556 |
| 相对未平滑的比例 | 1.000 | 0.500 | 0.330 | 0.246 | 0.196 | 0.162 | 0.139 | 0.121 | 0.108 |

### 10.5 本切片的验证记录

隔离 target `CARGO_TARGET_DIR=/private/tmp/prism-t-seamnormal`，`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`，全部 `--offline`：

- `cargo test -p prism_world_terrain --features mesh --offline` → lib **225 passed, 0 failed**（既有 205 + 本模块 20）；
- `cargo test -p prism_world_terrain --no-default-features --offline` → lib **221 passed, 0 failed**（既有 201 + 本模块 20），即平滑带不被任何 feature 门控；
- `cargo fmt -p prism_world_terrain -- --check` → 干净；
- `cargo clippy -p prism_world_terrain --features mesh --all-targets --no-deps --offline -- -D warnings` → `src/face_seam_normal_band.rs` 与 `text/unit/face_seam_normal_band_tests.rs` **0 条**诊断（`measure_first_ring` 的 8 参数在实现期已收成一个 `Written` 结构体）；crate 级仍被 §9 列出的既有 10 条告警阻断，那些文件不在本切片写集内。
