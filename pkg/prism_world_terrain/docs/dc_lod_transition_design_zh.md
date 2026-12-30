# Dual Contouring 混合 LOD 接缝（finer-neighbor 过渡网格）设计

- 版本：Prism 0.1.0
- 适用引擎：Prism `pkg/prism_world_terrain`（engine-neutral，`no_std + alloc`，CPU）
- 状态：SHIPPED
- 代码：`src/dc_lod_transition.rs`；测试：`text/unit/dc_lod_transition_tests.rs`

## 1. 范围

M6 缺口「Dual Contouring/Transvoxel 与 finer-neighbor 混合 LOD 接缝」在 CPU 端闭合：当 owner block 的某个面邻居为 2:1 更细（或更粗）时，生成把两侧边界顶点缝合起来、不留 T 形接缝的过渡三角形。

交付：

- 2:1 面过渡契约 `DcTransitionSeam`（owner/neighbor LOD，|Δ|=1）；
- 两侧边界折线 `DcTransitionRail`（开放或闭合）的整数格对齐校验与缝合；
- 带预算、可 fail-closed 的确定性索引网格 `DcLodTransition`，可直接以 `append_to` / `append_into` 拼接到 `DualContouringMesh` 的索引流；
- 无裂缝、绕序、确定性的可执行证明（14 项单元测试）。

明确不做（本轮不作承诺）：

- GPU / shader / RHI / renderer graph 接线；不做 GPU vertex morph 或屏幕空间缝合；
- 不实现 Transvoxel 的 3 级及以上过渡（`|ΔLOD| > 1` 直接拒绝）；
- 不重新提取 owner 内部几何，不接管 `dual_contouring.rs` 的顶点放置；
- 不处理跨面（cube-sphere face 边界）接缝与法线平滑，只做同面内两侧边界的拓扑缝合。

## 2. 与 `lod_seam.rs` 的分工

`lod_seam.rs` 的 `HeightfieldLodSeamPlan` 只服务于**平面高度场规则网格**：边界是 tile 的四条整数边，coarse 侧样本点位置由高度场采样确定，另带 morph records 供 CPU 高度混合。

本模块服务于**DC 等值面**：边界是一条任意折线（等值面与 block 面的交线），顶点由每 cell 的 QEF 解落在面内任意位置，且可能闭合（等值面穿过面形成环）。因此不能复用 tile 边参数化，只沿用同一条拓扑规则：**每个 coarse 段固定 3 个三角形、边界上不出现 fine-only 顶点**，从而结构性地排除 T 形接缝。两模块互不依赖。

## 3. 契约与不变量

### 3.1 输入：两侧边界折线

`DcTransitionRailVertex { position: [f32;3], normal: [f32;3], face_uv: DcFaceParam }`。`position`/`normal` 与 `DualContouringMesh` 的 ABI 完全一致。`face_uv` 是**面内整数格坐标**（单位为 finer 侧 cell），是 2:1 校验的唯一依据，不参与任何浮点比较。

`DcTransitionRail` 由 `open`（≥2 顶点，首尾不连接）或 `closed`（≥3 顶点，末点与首点相连）构造，并在构造期拒绝少于下限的输入（`InvalidRail`）。

### 3.2 LOD 邻接

`DcTransitionSeam::new(owner_lod, neighbor_lod)` 要求 `|owner - neighbor| == 1`，否则 `LodDeltaNotAdjacent`（相等表示无需过渡，差 ≥2 不是 2:1）。`coarse_lod()` / `fine_lod()` / `ratio()`（恒为 `DC_TRANSITION_LOD_RATIO = 2`）/ `owner_is_finer()` 给出无歧义的方向。

### 3.3 输出

`DcLodTransition`：顶点顺序 = coarse rail 全部顶点，再 fine rail 全部顶点（`stats().coarse_vertices` / `fine_vertices` 记录分界）；三角形按 coarse 段序号递增输出，每段固定 3 个。`stats()` 给出 `vertices / segments / triangles / interior_edges / boundary_edges / work_units / peak_bytes`，`seam()` 回带 LOD 对。

### 3.4 失败语义

`DcTransitionLimits` 的五个上限（顶点、三角形、work units、逻辑峰值字节、坐标绝对值）在**任何分配之前**按下式精确计算并准入；任一项越界返回对应错误，不产生部分拓扑（`build` 返回 `Err` 时没有对象被发布，调用方的目标 Vec 也未被触碰）。

`DcTransitionError` 覆盖：`LodDeltaNotAdjacent`、`NotTwoToOne`、`InvalidRail`、`RailMismatch`、`NonFiniteVertex`、`DegenerateNormal`、`CoordinateRange`、`SizeOverflow`、`VertexLimit`、`TriangleLimit`、`WorkLimit`、`ByteLimit`、`AllocationFailed`、`DegenerateTriangle`、`InconsistentOrientation`、`CrackDetected`、`IndexOverflow`、`TargetMismatch`。所有路径返回 `Result`，`src` 内无 `unwrap`/`expect`/`panic!`，无 `unsafe`（crate 级 `#![forbid(unsafe_code)]`）。

## 4. 拓扑规则：如何保证 2:1 对齐与无裂缝

设 coarse 段数 `S`，fine 段数 `2S`，两侧顶点为 `C[0..=S]`、`F[0..=2S]`（闭合时下标取模）。对第 `k` 段输出：

```
T1 = (C[k],   C[k+1], F[2k+2])
T2 = (C[k],   F[2k+2], F[2k+1])
T3 = (C[k],   F[2k+1], F[2k]  )
```

即从 `C[k]` 出发的扇形，对角线固定（`C[k]–F[2k+2]`、`C[k]–F[2k+1]`），不带任何浮点排序或角度判断。

**2:1 对齐**：`build` 在生成任何顶点前，对每个 coarse 段做纯整数校验：`coarse[k].face_uv.lattice_step(coarse[k+1].face_uv) == Some(2)`（单轴、步长恰为 2），`midpoint` 存在（因单轴步长 2 使坐标和为偶数），且 `fine[2k] == coarse[k]`、`fine[2k+1] == midpoint`、`fine[2k+2] == coarse[k+1]`。任一不成立返回 `NotTwoToOne`。因此对齐是**由整数恒等式判定的**，不存在 `eps` 或「差不多」的容差。

**无裂缝（结构性论证）**：第 `k` 段的 9 条有向边可精确分类（下文 `Cn = C[k+1]`、`far = F[2k+2]`、`mid = F[2k+1]`、`near = F[2k]`）：

| 有向边 | 归属 |
|---|---|
| `C[k]–Cn` | coarse rail 段（边界） |
| `far–mid`、`mid–near` | fine rail 段的**反向**（边界，fine 侧按自身绕序持有一条边） |
| `C[k]–far`（T1/T2）、`C[k]–mid`（T2/T3） | 段内两条对角线，各被两三角形成对共享（内部） |
| `Cn–far`、`near–C[k]` | 与**相邻段**配对：本段的 `near–C[k]` 正是上一段的 `Cn–far`（内部）；仅在首/末段退化为两端截面（边界） |

由此得到精确计数（`S` = coarse 段数）：开放 seam `V = 3S+2`、边界边 `3S+2`、内部边 `3S-1`；闭合 seam `V = 3S`、边界边 `3S`、内部边 `3S`。两者都满足 `3T = 2·内部 + 边界`（`T = 3S`），即**内部边恰好出现 2 次、边界边恰好出现 1 次**，且边界边集合 = 两条 rail 的段集合（开放 seam 另加两端截面 2 条）。

关键点：fine-only 顶点 `F[2k+1]` 只出现在 T2/T3 与两条段内对角线上，**从不出现在任何边界边上**；边界上只有 coarse rail 顶点与 fine rail 的偶数号顶点（它们就是 coarse 顶点本身）。因此 fine 侧不需要在 coarse 边界上额外吐点，T 形接缝在结构上不可能出现。

这些结论不是注释断言，而是 `transition_has_no_boundary_cracks` / `boundary_edges_pair_exactly_with_both_rails` 的断言内容（见 §6）。

**闭合 seam**：下标取模即可，`F[2S]` 回绕到 `F[0]`、`C[S]` 回绕到 `C[0]`，得到环带（annulus），`V - E + F = 0` 由测试验证。

**绕序**：三角形朝向由 `dot(面法线, 三顶点法线均值)` 决定（>0 保留，<0 交换 1/2 号顶点，非有限或恰为 0 返回 `InconsistentOrientation`），因此调用方把 rail 反过来列不会翻转整片过渡网格（`orientation_follows_normals_not_traversal_order` 证明正反两种输入都得到朝外的三角形）。

## 5. 确定性、复杂度与分配

- **逐字节确定性**：顶点按「coarse 全序 + fine 全序」写入，三角形按段序号写入；所有排序使用 `sort_unstable` 作用在 `u64` 边键上（`u64::from(a) << 32 | u64::from(b)`），全程不使用 `HashMap`/`HashSet`，因此输出与哈希种子、插入顺序无关。`identical_inputs_are_bitwise_stable` 用 `f32::to_bits` 比对位置/法线/索引。
- **不分配临时 Vec（热路径）**：`build_with_scratch` 复用调用方的 `DcTransitionScratch`（两个 `Vec<u64>`，分别持有有向边键与无向边键），稳态重建不再分配（`scratch_reuse_preserves_output` 断言容量保留）；`build` 是「自建 scratch」的便捷形态。逻辑峰值字节按 `24V`（顶点+法线）+ `12T`（索引）+ `48T`（scratch 两份 `u64` 键）精确计入并准入，即 `24V + 60T`。
- **复杂度**：校验与生成 `O(S + V)`，边配对 `O(T log T)`（`sort_unstable` + `partition_point` 计数），无嵌套线性扫描。
- **work_units**：`8S + 2V + 3T + 8 * (3T)`，作为预算锚点，与实际循环次数同阶。

## 6. 无裂缝的可执行证明

`text/unit/dc_lod_transition_tests.rs`（14 项，两个 fixture：4 段开放 seam 与 1 格闭合环带）：

| 测试 | 断言的事实 |
|---|---|
| `transition_has_no_boundary_cracks` | 无向边计数：恒为 1（边界）或 2（内部），出现 3 次以上即 panic；计数与 `stats()` 一致；三角形面积非零、`dot(面法线, 顶点法线均值) > 0` |
| `boundary_edges_pair_exactly_with_both_rails` | 把网格边界边按 `f32::to_bits` 转成位置对多重集合，与「两条 rail 全部段 + 开放 seam 两端截面」**多重集合相等**：既不缺失也不重复 |
| `closed_ring_seam_is_an_annulus` | 闭合 fixture：`segments=4, vertices=12, triangles=12, boundary=12, interior=12`，`V-E+F=0` |
| `orientation_follows_normals_not_traversal_order` | 两条 rail 反向列举后仍全部朝外，且边界多重集合与正向一致 |
| `identical_inputs_are_bitwise_stable` | 同输入两次构建，位置/法线按位、索引逐一相等 |
| `scratch_reuse_preserves_output` | 复用 scratch 三次构建结果相等，容量保留 |
| `lod_guard_requires_adjacent_levels` | `|Δ|≠1` 全部 `LodDeltaNotAdjacent`；ratio/方向派生正确 |
| `non_two_to_one_rails_are_rejected` | 段数不对、midpoint 参数漂移、共享截面参数漂移、coarse 对角跳步、fine 跳步 —— 5 种非 2:1 输入全部 `NotTwoToOne` |
| `closure_mismatch_is_rejected` | 一侧开放一侧闭合 → `RailMismatch` |
| `budgets_fail_closed_before_publication` | 四个预算各减 1 全部拒绝且返回对应错误；**精确值**全部准入（不差一） |
| `coordinates_and_normals_are_validated` | NaN 坐标、1e12 超界、零法线、inf 法线分别报错 |
| `invalid_and_degenerate_rails_are_rejected` | 少于下限的 rail 报 `InvalidRail`；两侧重合的退化 seam 报 `DegenerateTriangle` |
| `append_offsets_indices_and_rejects_overflow` | 已有 1 个顶点时 `append_to` 返回 base=1 且索引整体偏移；`append_into` 索引-only；`u32::MAX` base 报 `IndexOverflow` 且不写入；位置/法线长度不等报 `TargetMismatch` |
| `sheet_appends_onto_a_dual_contoured_index_stream` | 真实 `DualContouringMesh` 提取结果 + seam 拼接：base 等于原顶点数，原有索引前缀逐项不变，全部索引落在合并后的顶点范围内 |

## 7. 多维质量评估

| 维度 | 现状 | 依据 / 取舍 |
|---|---|---|
| 性能 | 满足 | 生成 `O(S)`、配对 `O(T log T)`；稳态零分配（scratch 复用）；无锁、无 panic 路径；预算在分配前 |
| 效果 | 满足（CPU 拓扑层） | 内部边恰 2 次、边界边与两侧 rail 精确配对、面积非零、绕序由法线与几何决定；视觉连续性/法线跨缝平滑不在本切片 |
| 易用性 | 满足 | 4 个构造器 + 2 个消费入口；`build` 免 scratch、`build_with_scratch` 给热路径；错误枚举带 `Display` 语义化字段 |
| 易维护性 | 满足 | 单文件单职责；`no_std + alloc`；与 `DualContouringMesh` 同 ABI；与 `lod_seam.rs` 明确分工；注释写 why（为何整数格、为何 3 三角、为何不做 QEF 重算） |
| 易拓展性 | 部分 | 拓扑规则固定为 2:1（`DC_TRANSITION_LOD_RATIO` 单点定义）；3 级以上过渡需新增模式而非改参数——这是本轮的有意取舍（Transvoxel 的多级 stitch 需要不同的 cell 分解） |
| 易迭代性 | 满足 | 无 feature 门控（DC 本体也无），默认 feature 与 no-default 都编译；预算/错误可增量扩展 |
| 健壮性 | 满足 | 全 `Result`；预算 fail-closed；`CrackDetected` 作为内部自检兜底；确定性测试可复现 |
| 安全 | 满足 | crate 级 `#![forbid(unsafe_code)]`；索引与 `u32` 溢出显式检查；坐标/法线有限性校验 |

**关键取舍**：把「两侧边界顶点」作为输入而非在本模块重算 QEF。原因是 DC 的边界顶点是整 cell 的 QEF 解，重算会与 `dual_contouring.rs` 的分布耦合，产生逐位一致性问题；代价是调用方必须先拿到两侧边界折线（这本来就是混合 LOD 场景的既有产物）。

**已知未覆盖项**：GPU/RHI 与 renderer graph 接线、3 级以上过渡、跨 face 接缝、法线跨缝平滑、GPU vertex morph、真实渲染帧时与画质验收。均为 `PLANNED`。

## 8. 验证记录

隔离 target `CARGO_TARGET_DIR=/private/tmp/prism-t-dc`，`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`，全部 `--offline`：

- `cargo test -p prism_world_terrain --features mesh --offline` → lib **167 passed, 0 failed**（其中本模块 14 项；其余为既有测试），`tests/` 两个集成目标 0 项，doctest 0 项；
- `cargo test -p prism_world_terrain --no-default-features --offline` → lib **163 passed, 0 failed**，本模块 14 项同样全绿（无 feature 门控，`no_std` 路径可用）；
- `cargo clippy -p prism_world_terrain --features mesh --all-targets --no-deps --offline` → 本模块 **0 条**诊断；
- `cargo fmt --manifest-path pkg/prism_world_terrain/Cargo.toml -- --check` → 干净（exit 0）。

限制说明：crate 级 `-D warnings` 仍会因 **10 条既有告警** 失败（`bake.rs` 2、`dual_contouring.rs` 4、`planet_mesh.rs` 1、`planet_publication.rs` 3；clippy 0.1.96 新增的 `manual_is_multiple_of` / `manual_abs_diff` / `let_and_return` / `collapsible_if` 等），这些文件均不在本切片写集内，本轮未改动。
