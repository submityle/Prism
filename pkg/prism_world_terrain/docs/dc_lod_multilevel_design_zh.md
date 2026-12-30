# Dual Contouring 多级混合 LOD 接缝（`|ΔLOD| >= 2` 分层 2:1 阶梯）设计

- 版本：Prism 0.1.0
- 适用引擎：Prism `pkg/prism_world_terrain`（engine-neutral，`no_std + alloc`，CPU）
- 状态：SHIPPED（`|ΔLOD| = 1..=8` 的 CPU 拓扑闭合；GPU/RHI 接线、跨 face 接缝、法线平滑为 PLANNED）
- 代码：`src/dc_lod_multilevel.rs`；测试：`text/unit/dc_lod_multilevel_tests.rs`
- 依赖：复用 `src/dc_lod_transition.rs` 的 `DcTransitionRail` / `DcTransitionRailVertex` / `DcFaceParam` / `DcTransitionScratch` / `DcLodTransition` / `DcTransitionError`，**不修改其公开签名与语义**

## 1. 范围

补齐 M6 缺口「Transvoxel 多级 stitch 未完成」：当 owner 面邻居比它细（或粗）**不止一级**时，仍要生成不留 T 形接缝的过渡三角形。上一轮 `dc_lod_transition.rs` 只覆盖 `|ΔLOD| == 1`，`|ΔLOD| >= 2` 直接 `LodDeltaNotAdjacent` 拒绝。

交付：

- 多级过渡契约 `DcMultiLevelSeam`（`|ΔLOD| = 1..=DC_MULTILEVEL_MAX_DELTA = 8`，即 ratio ≤ 256）；
- `d = |ΔLOD|` 层**嵌套 2:1 阶梯**（stacked ladder）：level 0 = coarse rail，level d = fine rail，中间 level 1..d−1 为按闭式公式生成的合成环，每层与下一层之间复用已发货的 3 三角/段的 2:1 fan；
- fail-closed 预算与错误类型（18 个既有变体一一映射 + 6 个新变体）；
- 热路径 scratch（`DcMultiLevelScratch`，两种 `d` 都稳态零分配）；
- `append_to` / `append_into`，语义与 2:1 版逐字一致，可直接拼进 `DualContouringMesh` 的索引流；
- 可执行证明（18 项单元测试：任意 `d∈1..=4`、任意段数 `S∈1..=4`、开放/闭合 rail）。

明确不做（PLANNED）：

- GPU / shader / RHI / renderer graph 接线，GPU vertex morph；
- 跨 face（cube-sphere 面边界）接缝与法线跨缝平滑；
- 非 2 幂的 LOD 比（ratio 必须是 `2^d`）；
- `d > 8`（`2^9 = 512` 倍的段数膨胀在 block 级已无实际意义，且 `u32` 索引容量会成为常态瓶颈）。

## 2. 与 `dc_lod_transition.rs` 的分工

| | `dc_lod_transition.rs`（已发货） | `dc_lod_multilevel.rs`（本切片） |
|---|---|---|
| 输入 | `DcTransitionSeam`（`|Δ| == 1`） | `DcMultiLevelSeam`（`|Δ| = 1..=8`） |
| 几何 | 单段 3 三角 fan | `d` 层阶梯，每 band 同一 fan |
| `d == 1` | 唯一实现 | **委派**给既有 `DcLodTransition::build_with_scratch`，输出逐位一致 |
| `d >= 2` | 拒绝 | 原生发射 + 一次联合校验 |

调用方持有 `DcMultiLevelSeam`，需要单级视图时用 `single_level() -> Option<DcTransitionSeam>` 取回既有契约对象。两条入口在 `d == 1` 上产出一致（`single_level_entry_is_the_shipped_sheet` 断言位置/法线按 `f32::to_bits` 相等、索引逐项相等、`stats` 逐字段相等）。

## 3. 契约与不变量

### 3.1 LOD 距离

`DcMultiLevelSeam::new(owner_lod, neighbor_lod)`：`|owner - neighbor| == 0` → `LodDeltaZero`；`> DC_MULTILEVEL_MAX_DELTA (8)` → `LodDeltaTooLarge`。`delta()` / `ratio() = 1 << delta` / `coarse_lod()` / `fine_lod()` / `owner_is_finer()` 给出无歧义方向；`single_level()` 在 `d == 1` 时返回等价的 `DcTransitionSeam`。

### 3.2 输出布局

`DcMultiLevelTransition` 的顶点顺序固定为 **level 0（coarse rail）→ level 1..d−1（合成环）→ level d（fine rail）**。设 coarse 段数 `S`、`e = 1`（开放）/`0`（闭合）：

```
level_len(i)     = (S << i) + e            // 该层顶点数
level_segments(i)=  S << i                  // 该层段数
level_offset(i)  =  S * ((1 << i) - 1) + i * e   // 该层首顶点在输出中的下标
```

`level_vertex_offset(i)` / `level_vertices(i)` / `level_segments(i)` 对 `i ∈ 0..=d` 返回 `Some`，越界返回 `None`；`levels() == d`，`stats().segments == S`。

### 3.3 预算与失败语义

`DcMultiLevelLimits { max_delta, max_vertices, max_triangles, max_work_units, max_bytes, max_abs_coordinate }` 在**任何分配之前**按闭式公式精确计算并准入，任一项越界即返回对应错误，不产生部分拓扑（`build` 返回 `Err` 时没有对象发布，调用方目标 `Vec` 也未被触碰）。

`DcMultiLevelError` 共 24 个变体：`LodDeltaZero`、`LodDeltaTooLarge`、`LodDeltaExceedsLimit`、`NotPowerOfTwoSubdivision`、`CoarseSegmentNotAxisAligned`、`ClosedRailOddSegments` 为本模块新增；其余 18 个（`LodDeltaNotAdjacent`、`NotTwoToOne`、`InvalidRail`、`RailMismatch`、`NonFiniteVertex`、`DegenerateNormal`、`CoordinateRange`、`SizeOverflow`、`VertexLimit`、`TriangleLimit`、`WorkLimit`、`ByteLimit`、`AllocationFailed`、`DegenerateTriangle`、`InconsistentOrientation`、`CrackDetected`、`IndexOverflow`、`TargetMismatch`）与 `DcTransitionError` 同名同义，`impl From<DcTransitionError>` 一一映射，已有 match 不需要新增分支。全部路径返回 `Result`，`src` 无 `unwrap`/`expect`/`panic!`/`unsafe`。

### 3.4 primitive 边界一律 fail-closed

| 边界 | 错误 |
|---|---|
| 两侧 rail 一开一闭 | `RailMismatch` |
| 闭合 rail 段数为奇数（无法用 2:1 闭合） | `ClosedRailOddSegments` |
| `fine.segments() != S * 2^d` | `NotPowerOfTwoSubdivision` |
| coarse 段不是单轴整数步（对角/零步） | `CoarseSegmentNotAxisAligned` |
| coarse 段轴步长不是 `2^d` | `NotPowerOfTwoSubdivision` |
| fine 锚点不在 coarse 顶点上 / 段内不是单位步 / 段末越界 | `NotPowerOfTwoSubdivision` |
| `d > limits.max_delta` | `LodDeltaExceedsLimit` |

不静默降级、不夹取、不猜中点。

## 4. 分层拓扑：`d` 层 2:1 阶梯

### 4.1 层级

`level 0 = coarse rail`（`DcTransitionRail` 原样，`S` 段），`level d = fine rail`（`S·2^d` 段），`level i`（`0 < i < d`）是合成环：`S·2^i` 段。band `i`（`i = 0..d`）把 level `i` 当作 coarse 侧、level `i+1` 当作 fine 侧，**逐字复用已发货的 fan**：

```
T1 = (C[k],   C[k+1],  F[2k+2])
T2 = (C[k],   F[2k+2], F[2k+1])
T3 = (C[k],   F[2k+1], F[2k]  )
```

其中 `C` = level `i`，`F` = level `i+1`，闭合 seam 下标取模。因此每 band 每段仍固定 3 个三角形，`d == 1` 时整片就是已发货实现。

### 4.2 合成顶点（虚拟环）的闭式定义

对 level `i` 的顶点 `j`（`0 < i < d`）：`span = 2^i`、`k = j / span`、`r = j % span`、`m = j « (d - i)`、`w = i / d`：

```
chord    = coarse[k].position                                    (r == 0)
         = lerp(coarse[k].position, coarse[k+1].position, r/span) (r > 0，闭合时 k+1 回绕)
position = lerp(chord, fine[m].position, w)
normal   = coarse[k].normal
```

即：位置沿「coarse 弦 → 对应 fine 顶点」做**线性混合**，权重只依赖层号；法线取所属 coarse 祖先的法线。`i = 0` 时 `w = 0` 还原 coarse 顶点（`m = j·2^d` 也恰是 fine 的 coarse 锚点），`i = d` 时 `w = 1` 还原 fine 顶点——两端由 rail 原样拷贝，不经过浮点混合，所以粗/细两侧的顶点**逐位等于输入**。

线性（而非平滑步）混合是有意选择：它在 `d` 层之间保持共线，合成环必然落在两侧 rail 张成的带状区域内，不会自交；同时每次重建的浮点运算序列完全固定（`a + (b - a) * t`，单次乘加），因此逐位可复现。

### 4.3 整数格对齐：为什么「锚点 + 单位步」足够

`face_uv` 是唯一依据，全部整数比较。对每个 coarse 段 `k`：`lattice_step(coarse[k], coarse[k+1]) == Some(2^d)`（单轴），`fine[k·2^d].face_uv == coarse[k].face_uv`，段内 `2^d` 个 fine 单元步全部 `== Some(1)`，段末锚点 `fine[(k+1)·2^d] == coarse[k+1]`。

引理：若 `coarse[k] = (u, v)`、`coarse[k+1] = (u + 2^d, v)`（或 v 轴同理），且段内 `2^d` 个 fine 单元步都是单位步、两端锚点相等，则 fine 参数序列必为 `(u, v), (u+1, v), ..., (u+2^d, v)`（单调、无跳步、无重复）——因为每步恰为 1 且总位移恰为 `2^d`。于是 level `i` 的合成参数（`j « (d - i)` 号 fine 顶点）自动是 coarse 段的 `2^i` 等分。

这条引理把「合成层是否落在 coarse 格点上」从浮点问题降为整数问题：**不需要**在合成层上再做任何插值/取整，也就不存在 eps 容差。

### 4.4 无裂缝证明

固定 band `i` 与段 `k`（`C = level i`，`F = level i+1`，`Cn = C[k+1]`、`far = F[2k+2]`、`mid = F[2k+1]`、`near = F[2k]`）。9 条有向边精确分类：

| 有向边 | 归属 |
|---|---|
| `C[k]–Cn` | level `i` rail 段：在 band `i` 里出现 1 次；在 band `i−1` 里作为 fine rail 段的**反向**出现 1 次（`i = 0` 除外） |
| `far–mid`、`mid–near` | level `i+1` rail 段的**反向**，在 band `i` 出现 1 次，在 band `i+1` 作为 coarse rail 正向出现 1 次（`i+1 = d` 除外） |
| `C[k]–far`（T1/T2）、`C[k]–mid`（T2/T3） | 段内两条对角线，各被同段两三角形成对共享（内部） |
| `Cn–far`、`near–C[k]` | 与相邻段配对：本段 `near–C[k]` 正是上一段的 `Cn–far`（内部） |

于是逐层归纳：

1. **level 0 rail**：只在 band 0 里出现（作为 coarse 侧），无配对 → 边界。
2. **level `i` rail（`0 < i < d`）**：在 band `i−1` 作为 fine rail 出现一次（反向），在 band `i` 作为 coarse rail 出现一次（正向）→ 内部边，且两次绕序相反（`InconsistentOrientation` 自检会验证）。
3. **level `d` rail**：只在 band `d−1` 里出现（fine 侧）→ 边界。
4. **开放 seam 的 2d 条梯边**：band `i` 的 `k=0` 梯边 `(level_i[0], level_{i+1}[0])`、`k=S_i−1` 的 `(level_i[last], level_{i+1}[last])`，每 band 各 2 条，各出现 1 次 → 边界；它们正是阶梯两端每层的截面。
5. **闭合 seam**：`k = S_i−1` 处 `Cn`/`far` 回绕到 0，末段的 `near–C[k]` 与首段的 `Cn–far` 仍是同一条边，**且 `(level_i[0], level_{i+1}[0])` 与回绕段的 `(C[0], F[0])` 成对** → 那 2d 条梯边退化为内部边，没有开放截面。

因此：每个无向边在整片里出现 **1 次（边界）或 2 次（内部、双向各一次）**，绝不出现 3 次。T 形接缝（边界上出现悬挂顶点）在结构上不可能：fine-only 顶点只出现在段内对角线与 fine rail 段上，从不落在任何边界边上。

### 4.5 计数公式与欧拉特征

```
V = S·(2^(d+1) − 1) + (d+1)·e        顶点
T = 3·S·(2^d − 1)                    三角形
B = S·(1 + 2^d) + 2·d·e              边界边
I = S·(4·2^d − 5) − d·e              内部边
χ = V − (B + I) + T = e              （开放 = 1，闭合 = 0）
work = Σ_{i=0..d-1} [ 8·S_i + 2·(L_i + L_{i+1}) + 81·S_i ]
peak = 24·V + 60·T
```

`d == 1` 时 `V = 3S + 2e`、`T = 3S`、`B = 3S + 2e`、`I = 3S − e`、`work = 95S + 4e`、`peak = 24V + 60T`，与 `dc_lod_transition_design_zh.md` §4 的既有数字逐项相同——即多级公式在 `d = 1` 退化为已发货公式。

小样例（手推核对，测试逐一断言）：`S=1, d=1, 开放`：`V=5, T=3, B=5, I=2, χ=1`；`S=1, d=2, 开放`：`V=10, T=9, B=9, I=9, χ=1`；`S=4, d=2, 闭合`：`V=28, T=36, B=20, I=44, χ=0`。

### 4.6 绕序

与已发货实现相同的规则：每个三角形取 f64 面法线，与三顶点法线均值点乘；`< 0` 交换 1/2 号顶点；非有限或面法线平方长 `<= 1e-24` → `DegenerateTriangle`；换向后仍 `<= 0` → `InconsistentOrientation`。因此调用方把 rail 反向列举不会翻转整片过渡网格。

## 5. 确定性、复杂度与分配

- **逐字节确定性**：顶点按 level 全序、三角形按 band/段序号写入；合成顶点用固定次序的 `f32` 乘加；校验用 `sort_unstable` 作用在 `u64` 边键上，无 `HashMap`/`HashSet`。`rebuild_is_bit_identical` 用 `f32::to_bits` 比对位置/法线、逐项比对索引与 `stats`，并断言结构相等。
- **热路径零分配**：`build_with_scratch` 复用调用方 `DcMultiLevelScratch`（内嵌一个 `DcTransitionScratch` 供 `d == 1` 委派路径、两个 `Vec<u64>` 供分层校验），稳态重建不新增分配且容量保留（`scratch_reuse_retains_capacity`）；`build` 是自建 scratch 的便捷形态。
- **复杂度**：生成 `O(V + T)`；校验 `O(T log T)`（`sort_unstable` + `partition_point`）；无嵌套线性扫描、无每 band 的独立实现（因此没有 `d` 个中间对象）。
- **work 预算**：`8·S_i + 2·(L_i + L_{i+1}) + 81·S_i` 每 band 求和，与实际循环次数同阶；`peak` 把顶点+法线（`24V`）、索引（`12T`）、校验键（`48T`）精确计入。

## 6. 可执行证明（18 项，`text/unit/dc_lod_multilevel_tests.rs`）

外部 ABI 断言，不复用被测模块的私有校验器；f64 数学 helper 在本文件内独立实现。

| 测试 | 断言的事实 |
|---|---|
| `open_seams_are_crack_free_for_every_delta_and_span` | `S∈1..=4 × d∈1..=4` 开放：无向边计数恒 1/2（≥3 即失败）、计数与 `stats` 一致、面积非零、绕序朝法线、Euler `χ=1`、六条计数公式逐项相等、索引全在界内 |
| `closed_seams_wrap_without_cracks` | `cells∈1..=2 × d∈1..=4` 闭合环带：同上，`χ=0`，两条 rail 顶点数等于段数 |
| `boundary_edges_match_both_rails_bitwise` | 边界位置对多重集合 **逐位** 等于「coarse rail 段 + fine rail 段 + 开放端 2d 条梯边」；闭合 seam 严格只有两条 rail |
| `single_level_entry_is_the_shipped_sheet` | `d=1` 与 `DcLodTransition` 输出逐位/逐项相等，`levels=1`、`synthetic_vertices=0` |
| `every_band_reproduces_the_shipped_two_to_one_fan` | `d∈2..=4`：把每 band 的两层从输出切出来（band-local 单位格参数），用 `DcLodTransition` 重建，逐索引、逐顶点位置/法线相等；band 索引长度之和等于整片 |
| `rebuild_is_bit_identical` | 同输入两次构建：位置/法线按位、索引逐项、`stats` 与结构相等 |
| `scratch_reuse_retains_capacity` | 首次 `edge_capacity()=0`，`d=3` 构建后 > 0 且复用后不缩小；`d=1` 路径填 `adjacent_edge_capacity()` |
| `lod_delta_admission_is_explicit` | `|Δ|=0`→`LodDeltaZero`；`|Δ|=9`→`LodDeltaTooLarge`；`|Δ|=8` 准入且 `ratio=256`；方向、`coarse_lod/fine_lod`、`single_level()` 正确 |
| `delta_beyond_the_limit_is_refused` | `max_delta=1` 时 `d=2`→`LodDeltaExceedsLimit`，`d=1` 准入 |
| `coarse_segment_must_step_one_axis` | 对角步、零步→`CoarseSegmentNotAxisAligned`；步长 1 对 `2^2`→`NotPowerOfTwoSubdivision` |
| `fine_rail_must_subdivide_the_coarse_lattice` | 段数不足、锚点偏移、段内重复参数、段末越界 4 种→`NotPowerOfTwoSubdivision` |
| `closed_rail_with_odd_segments_is_rejected` | 3 段闭合环→`ClosedRailOddSegments` |
| `closure_mismatch_is_rejected` | 一开一闭（两个方向）→`RailMismatch` |
| `budgets_fail_closed_before_publication` | 顶点/三角形/work/字节各减 1 全部拒绝且错误对应；**精确值**全部准入；`max_abs_coordinate` 为 0 / NaN→`CoordinateRange` |
| `coordinates_and_normals_are_validated` | NaN 坐标、`1e9` 超界、零法线、`inf` 法线分别报对应错误 |
| `level_accessors_describe_the_ladder` | 每层 `offset` 连续、`vertices = segments + e`、`segments = S·2^i`、覆盖全部顶点；越界返回 `None`；闭合时 `vertices == segments` |
| `append_rebases_and_rejects_overflow` | `append_to` base/长度/索引整体偏移正确；`append_into` 索引-only 偏移正确；长度不等→`TargetMismatch` 且不写入；`u32::MAX` base→`IndexOverflow` 且不写入 |
| `sheet_appends_onto_a_dual_contoured_index_stream` | 真实 `DualContouringMesh` 提取结果 + 多级 seam 拼接：base 等于原顶点数，原索引前缀逐项不变，全部索引落在合并后范围内 |

## 7. 多维质量评估

| 维度 | 现状 | 依据 / 取舍 |
|---|---|---|
| 性能 | 满足 | 生成 `O(V+T)`、校验 `O(T log T)`；两种 `d` 都稳态零分配；单趟发射，不构造每 band 中间对象 |
| 效果 | 满足（CPU 拓扑层） | 内部边恰 2 次、边界边与两侧 rail + 开放端梯边逐位配对、Euler 与闭式公式一致；视觉连续性/法线平滑不在本切片 |
| 易用性 | 满足 | `build` 免 scratch、`build_with_scratch` 给热路径；`single_level()` 让 `d=1` 可回落到既有契约；错误枚举与 2:1 版一一映射 |
| 易维护性 | 满足 | 与既有模块零重复实现：`d=1` 直接委派，`d≥2` 只在发射层新增代码；复用既有 rail/face/scratch 类型 |
| 易拓展性 | 部分 | ratio 固定为 2 的幂（`2^d`），由 `DC_MULTILEVEL_MAX_DELTA = 8` 单点限定；非 2 幂比与 `d > 8` 需新模式，属有意取舍 |
| 易迭代性 | 满足 | 无 feature 门控，默认/no-default 都编译通过；预算与错误可增量扩展 |
| 健壮性 | 满足 | 全 `Result`；预算 fail-closed；`CrackDetected` 兜底；合成顶点也走坐标/法线校验（混合可能溢出） |
| 安全 | 满足 | crate 级 `#![forbid(unsafe_code)]`；索引与 `u32` 溢出显式检查；所有 count 用 `checked_*` |

**关键取舍**：用 **d 层嵌套 2:1**（Transvoxel 的「分段阶梯」思路）而不是「一次性 d 级 fan」。原因是后者需要新的 cell 分解与新的无裂缝证明，而前者每一层都是已被 14 项测试验证过的 3 三角 fan，正确性可以逐层归约；代价是顶点数从 `3S+2` 增长到 `S·(2^(d+1)−1)`（`d=3` 时约 15S），但这是 ratio 本身带来的不可避免的边界采样密度。

**已知未覆盖项（PLANNED）**：GPU/RHI 与 renderer graph 接线、GPU vertex morph、跨 face 接缝、法线跨缝平滑、非 2 幂 LOD 比、`d > 8`、真实渲染帧时与画质验收。

## 8. 验证记录

隔离 target `CARGO_TARGET_DIR=/private/tmp/prism-t-multilod`，`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`，全部 `--offline`：

- `cargo test -p prism_world_terrain --features mesh --offline` → lib **185 passed, 0 failed**（既有 167 + 本模块 18），`tests/` 目标 0 项，doctest 0 项；
- `cargo test -p prism_world_terrain --no-default-features --offline` → lib **181 passed, 0 failed**（既有 163 + 本模块 18），即本模块不被任何 feature 门控；
- `cargo clippy -p prism_world_terrain --all-targets --no-deps --offline -- -D warnings` → `dc_lod_multilevel.rs` 与 `dc_lod_multilevel_tests.rs` **0 条**诊断；
- `cargo fmt -p prism_world_terrain -- --check` → 干净（exit 0）。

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
