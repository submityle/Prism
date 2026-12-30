# Dual Contouring 按 brick 增量重提取设计

- 版本：Prism 0.1.0
- 适用引擎：Prism `pkg/prism_world_terrain`（engine-neutral，`no_std + alloc`，CPU）
- 状态：SHIPPED（`dc_incremental` 的 dirty→closure、按 brick 重提取、跨砖拼装、四项预算、确定性；GPU/RHI 上传、brick 持久化缓存、跨 face 接缝为 PLANNED）
- 代码：`src/dc_incremental.rs`；只读辅助：`src/dual_contouring.rs` 的 `cell_corner_samples` / `validate_cell_samples` / `solve_cell_vertex` / `edge_incident_cells`（均为 `pub(crate)`，既有公开签名与语义未改）
- 测试：`text/unit/dc_incremental_tests.rs`（10 项）
- 依赖：`src/dual_contouring.rs`（`DualContouringGeometry` / `DualContouringCellRegion` / `DualContouringLimits` / `DualContouringError` / `AmbiguousTopology` fail-closed）、`src/volume_bake.rs`（`SdfGrid` / `VolumeRegion` / `SdfGridChange`）

## 1. 范围

SDF 只有少数 brick 变化时，不再重发整张网格：给「哪些 SDF 体素（样本）变了」或「哪些 brick 变了」，只重建受影响 brick 的一层邻域，并输出「被替换的 brick 网格块集合 + 其余保留」的可发布结果，且拼装后与全量重提取**逐位相同**。

交付：

- `DcBrickLayout`：把 cell 域切成 `cells_per_brick` 的 brick 格，远侧 brick 截断而不补齐，砖线性序与全量 cell 扫描序一致；
- `DcReextractPlan`：脏砖 → 一层邻域闭包，顺序无关、`dirty`/`reextract` 均为 canonical 序；
- `DcBrickStore`：按 brick 持有 `DcBrickBlock`（顶点、法线、self-cell、quad），`refresh` / `refresh_from_samples` 三阶段 fail-closed 发布；
- `DcBrickAssembly`：把所有 block 拼成一份索引网格，顶点/三角形/归属与 `DualContouringMesh::build` 逐位一致；
- 四项预算 `DcIncrementalLimits` 与 `DcIncrementalStats`、`DcIncrementalError`（14 个变体）、`fingerprint()` 发布指纹；
- 可执行证明（10 项单元测试，见 §8）。

明确不做（PLANNED）：

- GPU/RHI 上传与 renderer graph 接线（本切片只到 CPU 可发布数据）；
- brick 级持久化/压缩缓存（后备存储仍是完整 `SdfGrid`，本切片不降低 SDF 侧内存）；
- 跨 face（cube-sphere 面边界）的增量重提取；
- 多线程/并行求解（确定性优先，`work` 计费按单线程线性模型）；
- 顶点合并、法线平滑等会引入跨砖超过一层的依赖。

## 2. 与既有模块的分工

| | `dual_contouring.rs`（已发货） | `dc_incremental.rs`（本切片） |
|---|---|---|
| 单位 | 整个 cell region 一次解完 | 一个 brick 一个 block |
| 顶点（cell）解算 | `solve_cell` | **复用**（经 `solve_cell_vertex` 转调，同一路径同一 `f32` 位型） |
| 跨符号判定 | `cell_values` + 既有规则 | **复用**（`cell_corner_samples` + `validate_cell_samples`，`AmbiguousTopology` 等 fail-closed 完全一致） |
| quad 归属 | `incident_cells` 取最小 cell | **复用**（`edge_incident_cells` 转调，最小 incident cell 即 owner） |
| 预算 | `DualContouringLimits`（cells/work/vertices/triangles/bytes） | `DcIncrementalLimits`（bricks/samples/work/bytes），公式与全量同源 |
| 遍历序 | cell `(z,y,x)`；quad `axis→z→y→x` | 同序（拼装后逐位一致） |

`dual_contouring.rs` 只新增 4 个 `pub(crate)` 只读包装：`cell_corner_samples`（不经既有 `raw()`，因为它内部 `expect`；改为把 `sample_q16` 的错误映射成 `RegionOutOfBounds`）、`validate_cell_samples`、`solve_cell_vertex`、`edge_incident_cells`。既有函数体一行未改。

## 3. 契约与不变量

### 3.1 brick 分区

`cell_dims = grid dimensions - 1`（每轴），`brick_dims[axis] = ceil(cell_dims[axis] / cells_per_brick)`。砖 `b` 的 cell 盒是 `[b*size, min((b+1)*size, cell_dims))`——**远侧截断、不补齐**，因此 brick 的 cell 盒两两不交并恰好覆盖整个 cell 域（`cell_domain_is_partitioned_exactly_once` 用 `Σ ∏(end−min) == cell 域体积` 断言）。

砖线性序 `index = x + nx*(y + ny*z)`，与全量提取的 `for z { for y { for x } }` 同向，所以「砖序 + 砖内 cell 序」是全量 cell 序的一个**分组重排**（这正是 §4 拼装能对齐的前提）。

### 3.2 样本窗口 `W(B)`

block 的顶点只由自己 cell 的 8 个角解出，但 quad 的 cross 判定用到 owner cell 的**对角**两个样本，且 owner cell 的 incident cell 可到 `end`。因此 brick 需要读的样本窗口是

```
W(B) = [cells.min, min(cells.end + 1, cell_dims) + 1)   每轴（半开）
```

即「自己 cell 的角」+「`+1` quad 层 cell 的远侧角」，4-cell brick 是 `6³ = 216` 个样本（相邻 brick 共享朝向那一层，窗口重叠是**有意的**，也按重叠量计费，见 §5）。

### 3.3 脏区 → 重提取集合

两种输入：

1. **brick 级脏区** `DcBrickLayout::plan(&[DcBrickId])`：`dirty` 校验→排序→去重，取 Chebyshev 距离 ≤ 1 的整块邻域，按砖格裁剪，再排序去重。
2. **样本级变更日志** `plan_from_samples(&[VolumeRegion])`：`VolumeRegion` 就是 `SdfGrid::resample` 返回的半开样本盒，可直接转发。变化样本 `s` 是 cell `s-1` 的 `+1` 角、也是 cell `s` 的 `0` 角，故脏 cell 盒是 `[max(0, min-1), min(end, cell_dims))`；把它映射到 brick 跨度 `[cell/bpb, (cell_end-1)/bpb + 1)` 得到脏砖，再走同一条闭包。空日志 / 域外区域分别得到零计划和 `SampleRegionOutOfBounds`。

**判据（为什么是一层闭包，且为什么这是保守的）**

- 顶点级：DC 顶点只由该 cell 的 8 角样本解出 ⇒ 含变化样本的 cell 所在 brick 必须重建。`cell_dims` 的 cell 盒按 brick 划分，所以「脏 cell 所在 brick」是下界。
- quad 级：quad 的存在性只看 owner cell（= 最小 incident cell）的对角两样本，这两样本都在 owner cell 的 8 角内；但 **owner cell 可以是 `s-1` 或 `s`**（同一样本既是下 cell 的远角也是上 cell 的近角），而这两个 cell 可以分属**相邻两个 brick**。所以 brick 级脏区必须向邻域扩张，否则边界处会漏掉「quad 消失/新增」的 brick。
- 因此取 ±1 的整块邻域（最多 27 块，格边裁剪到 8/12/18 块）。它包含上述两种依附关系，是**保守超集**：不会漏，但可能多做几块。
- 「不漏」不靠论证，靠实测：`changed_blocks` 用**在变更后网格上从零构建的 store** 当独立真值，逐块比较 `Option<&DcBrickBlock>`，断言「真实变化的 block 集合 ⊆ 计划闭包」。单砖、角砖、双远点、样本日志四种场景都跑了这个断言。

**顺序无关性**：`dirty` 先排序去重，闭包先排序去重，全部中间集合都是 `Vec` + 全序排序（无 `HashMap` 迭代序），所以任意排列（含重复、含冗余）都产出同一个 `DcReextractPlan`（`plan == plan`、`stats == stats`、`fingerprint` 相同、拼装结果 `==` 全部逐位比较）。

### 3.4 block 内容

`DcBrickBlock { id, cells, vertex_cells, positions, normals, quads }`：

- 顶点只在**自己的** cell 上产生（按 `(z,y,x)` 扫描，只收 active cell），`vertex_cells` 与 `positions`/`normals` 同长同序——拼装时靠它做二进制查找；
- `DcBrickQuad { edge, axis, flipped }` 只记 **cell 坐标**（`edge` 是 owner cell 对角顶点所在的样本格点），**不记顶点 id**。这是接缝不复制顶点的关键：跨砖 quad 由拼装阶段解析成全局 id，brick 之间不需要互相写对方的数据。

## 4. 拼接协议（`DcBrickStore::assemble`）

1. **顶点**：把每个 block 的 `(cell, position, normal)` 全部收集后按 `cell` 的 `(z, y, x)` 排序，再顺序写入 `positions`/`normals`。
   > 陷阱：**不能**按砖序 append block。砖覆盖 4 层 `z`，直接把砖 A 的全部顶点接在砖 B 后面会得到 `(z_brick, y_brick, x_brick, z_in, y_in, x_in)` 序，而全量提取是 `(z, y, x)`——两者不同。本切片第一版就是这么写的，`position bits match the full extraction` 直接失败；排序后逐位一致。出现在代码注释里，避免回归。
2. **三角形**：quad 按 `edge_key = (axis, z, y, x)` 排序（砖索引作 tie-break），与全量 `for axis { for z { for y { for x } } }` 的 primal-edge 遍历同序；每个 quad 出 2 个三角形，切分与绕序逐字复用全量规则：`parity = (x ^ y ^ z ^ axis) & 1`，`flipped`（`lower >= 0`）时 `[0,3,2,1]`，否则 `[0,1,2,3]`。
3. **顶点 id 解析**：对 quad 的 4 个 incident cell，在已排序的全局 `cells` 上二分查找得到全局顶点 id。cells 是分区，故唯一；找不到即 `CorruptQuad`。跨砖 quad 天然复用同一个顶点，接缝不产生重复顶点。
4. **归属**：每个三角形记 `triangle_bricks[i]` = 该 quad 的 owner brick，因此发布方可以只上传 `replaced()` 的块、并知道每个三角形属于谁。
5. 最后做与全量同源的收尾校验：`indices` 全部 `< vertex_count`，逐三角形 `dot(n,n) <= 1e-24 || dot(n, avg) <= 0` → `PrecisionLoss`。

拼装结果与 `DualContouringMesh::build` 的比较维度（`same_surface`）：顶点数、三角形数、`triangle_bricks` 长度 = 三角形数、每个 `positions[axis].to_bits()`、每个 `normals[axis].to_bits()`、`indices` 逐项相等。

## 5. 四项预算（fail-closed，三阶段）

| 预算 | 计费 | 常量 |
|---|---|---|
| `max_bricks` | `|closure|` | 重提取块数 |
| `max_samples` | `Σ_B |W(B)|`（含相邻 brick 的重叠 halo，保守计费） | 每块 `∏(end−min+2)` |
| `max_work_units` | `cells*3 + samples*6 + triangles` | 与全量同公式 |
| `max_bytes` | `cells*4 + vertices*(12+24+24) + quads*16 + triangles*12 + |closure|*4` | 保守峰值 |

执行顺序（任何一步失败都**不写 `blocks`、不改 `revision`**）：

1. **布局算术**：只用 `layout` 算出 `stats.bricks`/`stats.cells`/`stats.samples`，检 `max_bricks`、`max_samples`——**不读任何样本**；
2. **计数**：`count_brick` 逐 cell 求 active 与 quad 数（不分配输出缓冲），得到 `vertices`/`quads` → 算 `work_units` 与 `peak_bytes`，检剩余两项；
3. **求解与发布**：`build_block` 全部成功并 push 进 `staged`，之后才按 `brick_index` 一次性写 slots 并置 `revision = grid.revision()`。

所有计数用 `checked_*`，溢出报 `SizeOverflow`；`Shared`/`Vec` 预留失败报 `AllocationFailed`。

证据：`each_budget_minus_one_is_rejected_without_partial_publication` 先跑一次正常刷新拿到 `stats`，再逐项把限额设为 `stats.X - 1`，断言分别得到 `BrickLimit` / `SampleLimit` / `WorkLimit` / `ByteLimit`；四次被拒后断言 `fingerprint()` 与拼装结果与**发布成功后的状态逐位不变**（无半份结果）；最后把限额设为 `stats.X` 精确值，断言能通过且 `stats` 复现——证明边界两侧都不是 off-by-one。

## 6. 确定性与等价性

- **等价性**：同一 SDF 状态下，全量拼装与 `DualContouringMesh::build` 逐位相同（§4 的比较维度）。顶点解算走同一条 `solve_cell` 路径、同一个 `DualContouringGeometry`，所以 `f32` 位型不需要容差；三角形序与绕序同源。
- **增量 vs 全量**：先建 store（等价于全量）→ 改 SDF → `refresh`（只重建闭包）→ 拼装 → 与变更后网格上的 `DualContouringMesh::build` 逐位相同。单砖、角砖、双远点、空脏区、样本日志五种场景都断言了这一点。
- **两遍确定性**：同一输入跑两遍 store，逐项断言 `DcIncrementalOutput == ==`（plan/stats/revision）、`fingerprint` 相同、拼装结果 `==`，并对每个顶点位置/法线做 `to_bits()` 逐位比较。
- 无 `HashMap`/`HashSet` 参与决策、无并行、无浮点归约顺序变化（`sort_unstable` 的键在全序下唯一，退化时用砖索引做 tie-break）。

## 7. 多维质量评估

| 维度 | 现状 | 依据 / 取舍 |
|---|---|---|
| 性能 | 满足 | 单砖刷新的开销与「闭包块数 × 窗口样本数」成正比，与总 cell 数无关；三阶段中前两阶段不分配输出缓冲；`count_brick` 与 `build_block` 复用同一批只读辅助，没有二次遍历之外的重复工作 |
| 效果 | 满足（CPU 数据层） | 拼装与全量逐位相同（顶点/法线 `to_bits`、索引、三角形归属），发布方只上传 `replaced()` 的块；视觉结果与全量重建不可区分 |
| 易用性 | 满足 | 两种脏区输入（brick 集合 / `SdfGrid::resample` 的变更日志）直接对接，无需坐标换算；`assemble()` 一份索引网格 + 每三角形归属；`fingerprint()` 可做缓存/发布幂等判据 |
| 易维护性 | 满足 | 顶点解算、跨符号判定、quad 归属、切分绕序全部复用 `dual_contouring.rs`，本模块只有「分区 + 闭包 + 拼装 + 计费」；`dual_contouring.rs` 仅加 4 个只读包装 |
| 易拓展性 | 部分 | 闭包半径写死为 1（`plan` 里的 `-1..=1`），扩大半径要改成参数并重新论证预算；brick 尺寸是构造参数，已支持任意 `cells_per_brick ≥ 1` |
| 易迭代性 | 满足 | 无 feature 门控，default / no-default-features 都编译通过；错误枚举与进度可增量扩展 |
| 健壮性 | 满足 | 全 `Result`；`AmbiguousTopology`/`DisconnectedTopology` 等 fail-closed 与全量一致；四项预算 fail-closed 且失败零改动；`MissingBlock`/`CorruptQuad` 兜底拼装期的结构性错误；`#![forbid(unsafe_code)]` |
| 安全 | 满足 | 无 `unsafe`、无 `unwrap/expect/panic!`（`raw()` 的 `expect` 未被增量路径使用，改用 `map_err`）；所有 index/计数经 `checked_*` 或 `u32::try_from` |

**关键取舍**

1. **一层邻域取满 27 块**，而不是只取「`+1` 方向」的 13 块。原因：`plan_from_samples` 里一个变化样本会同时脏 `s-1` 与 `s` 两个 cell，脏砖因此可能在任意方向相邻；取满 ±1 让两种输入共用同一条闭包，代价是边界场景多重建几块空砖（空砖成本≈0）。
2. **block 只存 cell 坐标、不存顶点 id**：拼装期解析，换来接缝零顶点复制和「brick 之间无写依赖」。代价是拼装要多一次二分查找（`O(T log V)`）与一次全局排序。
3. **拼装必须按全局 cell 序重排顶点**：见 §4 的陷阱。它让「按砖增量发布」与「全量网格」在**顶点缓冲区层面**也可直接互换（否则每次增量都要重排整个 vertex buffer，等于全量重发）。
4. **不改 `Cargo.toml`**：新增模块与测试都挂在既有 crate 上，版本仍是 `0.1.0`，因此不新增 `docs/version` 条目。

**已知未覆盖项（PLANNED）**：GPU/RHI 上传与 renderer graph 接线、brick 级持久化/压缩缓存、跨 face（cube-sphere 面边界）增量、多线程求解、顶点合并与法线平滑（会引入超过一层的跨砖依赖）、`SdfGridChange::previous_revision` 的单调性校验（当前接受任意 revision，只按 `grid.revision()` 记发布版本）。

## 8. 验证记录

隔离 target `CARGO_TARGET_DIR=/private/tmp/prism-t-brick`，`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`，全部 `--offline`：

- `cargo test -p prism_world_terrain --features mesh --offline` → lib **293 passed, 0 failed**（基线 283 + 本模块 10），`tests/` 目标 0 项，doctest 0 项；
- `cargo test -p prism_world_terrain --no-default-features --offline` → lib **289 passed, 0 failed**（基线 279 + 本模块 10），即本模块不被任何 feature 门控；
- `cargo fmt -p prism_world_terrain -- --check` → 干净（exit 0）；
- `cargo clippy -p prism_world_terrain --features mesh --all-targets --no-deps --offline -- -D warnings` → `dc_incremental.rs` 与 `dc_incremental_tests.rs` **0 条**诊断；crate 级仍因 **10 条既有告警** 失败（均不在本切片写集内，本轮未改动）：

```
src/bake.rs:1552:67                 explicit call to `.into_iter()` in function argument accepting `IntoIterator`
src/bake.rs:1555:67                 explicit call to `.into_iter()` in function argument accepting `IntoIterator`
src/dual_contouring.rs:791:17       the loop variable `axis` is used to index `normal`
src/dual_contouring.rs:846:18       the loop variable `c` is only used to index `a`
src/dual_contouring.rs:853:26       the loop variable `c` is only used to index `a`
src/dual_contouring.rs:1011:23      manual implementation of `.is_multiple_of()`
src/planet_mesh.rs:1631:25          returning the result of a `let` binding from a block
src/planet_publication.rs:759:13    this `if` statement can be collapsed
src/planet_publication.rs:863:13    this `if` statement can be collapsed
src/planet_publication.rs:864:17    this `if` statement can be collapsed
```

10 项测试与覆盖点：

| 测试 | 覆盖 |
|---|---|
| `cell_domain_is_partitioned_exactly_once` | 砖分区不重不漏、线性序往返、远侧截断、窗口起点=首 cell |
| `full_store_assembly_matches_full_extraction` | 全量拼装 vs `DualContouringMesh::build` 逐位；归属是三角形的一个划分；空砖存在 |
| `single_dirty_brick_reextracts_exactly_its_one_layer_closure` | 单砖闭包精确相等、保留砖块逐位不变、真实变化集 ⊆ 闭包、拼装逐位 |
| `corner_dirty_bricks_clamp_and_never_miss_a_changed_block` | 两角（2×2×2=8 块/角，共 16）裁剪正确、保守不漏、拼装逐位 |
| `no_dirty_bricks_reextract_nothing` | 零重提取、`stats` 全 0、`fingerprint` 不变、拼装逐位 |
| `sparse_far_apart_dirty_bricks_form_a_union_and_ignore_order` | 双远点 = 两闭包并集；乱序+重复输入 `plan/stats/fingerprint/assemble` 全同 |
| `brick_report_and_change_log_plan_the_same_closure` | 样本日志与 brick 报告同闭包；日志推导（脏 cell→砖跨度）与暴力闭包一致；两条路径发布同一结果 |
| `each_budget_minus_one_is_rejected_without_partial_publication` | 四项各减一被拒、失败零改动、精确值可通过 |
| `two_incremental_runs_are_bit_identical` | 两遍 plan/stats/fingerprint/拼装/`to_bits` 逐位相同 |
| `foreign_grid_and_stray_brick_are_rejected` | 格砖越界、cell 域不同的网格、样本区域越界分别被拒 |
